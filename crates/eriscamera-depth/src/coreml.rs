//! Native macOS Apple Depth Pro 2 Core ML backend via `objc2-core-ml` and `objc2-foundation`.

use std::cell::RefCell;
use std::ffi::c_void;
use std::fs;
use std::path::{Path, PathBuf};
use std::ptr::NonNull;
use std::sync::{Mutex, mpsc};
use std::time::Instant;

use block2::{RcBlock, StackBlock};
use eriscamera_image::LinearRgbImage;
use half::f16;
use objc2::AnyThread;
use objc2::rc::Retained;
use objc2::runtime::{AnyObject, ProtocolObject};
use objc2_core_ml::{
    MLComputeUnits, MLDictionaryFeatureProvider, MLFeatureDescription, MLFeatureProvider, MLFeatureType,
    MLFeatureValue, MLModel, MLModelConfiguration, MLMultiArray, MLMultiArrayDataType,
};
use objc2_foundation::{NSArray, NSDictionary, NSError, NSInteger, NSNumber, NSString, NSURL};

use crate::error::DepthError;
use crate::math::{
    PreparedFrame, guided_upsample_depth, inverse_depth_to_meters, prepare_letterboxed_tensor, resize_plane_bilinear,
    unproject_depth_with_dims,
};
use crate::registry::{ModelComponent, ModelRegistry};
use crate::types::{
    DEFAULT_FALLBACK_FOCAL_35MM, DepthEstimator, DepthMap, DepthModelVariant, DepthRequest, DepthResolution,
    FocalSource, focal_35mm_equiv_to_px,
};

const DEFAULT_FOV_WIDTH: u32 = 896;
const DEFAULT_FOV_HEIGHT: u32 = 512;

/// Wrapper allowing a compiled Core ML `MLModel` to be owned by a `Send` estimator.
struct SendMlModel(Retained<MLModel>);

// SAFETY: Apple documents `MLModel` as thread-safe for concurrent inference and cross-thread
// ownership. `CoreMlDepthPro2` accesses its loaded models exclusively through `&mut self`.
unsafe impl Send for SendMlModel {}

#[derive(Debug, Clone)]
struct ModelIoSpec {
    input_name: String,
    input_data_type: MLMultiArrayDataType,
    input_rank: usize,
    input_hw: Option<(u32, u32)>,
    output_name: String,
    is_stateful: bool,
}

struct LoadedDepthModel {
    resolution: DepthResolution,
    compute_units: MLComputeUnits,
    model: SendMlModel,
    io: ModelIoSpec,
}

struct LoadedFovModel {
    model: SendMlModel,
    io: ModelIoSpec,
}

/// Native macOS Core ML estimator running Apple Depth Pro 2 multi-function `.mlpackage` models.
pub struct CoreMlDepthPro2 {
    registry: ModelRegistry,
    variant: DepthModelVariant,
    backend_label: String,
    depth_model: Option<LoadedDepthModel>,
    fov_model: Option<LoadedFovModel>,
}

impl CoreMlDepthPro2 {
    /// Creates a lazy Core ML estimator for `variant` using packages managed by `registry`.
    ///
    /// Model compilation and loading happen on first [`DepthEstimator::estimate`] call or
    /// explicitly via [`Self::preload`].
    pub fn new(registry: ModelRegistry, variant: DepthModelVariant) -> Self {
        let backend_label = format!("Depth Pro 2 ({} · Core ML)", variant.short_label());
        Self { registry, variant, backend_label, depth_model: None, fov_model: None }
    }

    /// Creates an estimator and eagerly compiles/loads the depth model for `resolution`.
    pub fn open(
        registry: ModelRegistry,
        variant: DepthModelVariant,
        resolution: DepthResolution,
    ) -> Result<Self, DepthError> {
        let mut estimator = Self::new(registry, variant);
        estimator.preload(resolution)?;
        Ok(estimator)
    }

    /// Returns the configured Depth Pro 2 model size variant.
    pub fn variant(&self) -> DepthModelVariant {
        self.variant
    }

    /// Returns the underlying model registry.
    pub fn registry(&self) -> &ModelRegistry {
        &self.registry
    }

    /// Compiles (if not cached as `.mlmodelc`) and loads the depth model for `resolution`.
    pub fn preload(&mut self, resolution: DepthResolution) -> Result<(), DepthError> {
        self.ensure_depth_model(resolution, None)?;
        Ok(())
    }

    fn ensure_depth_model(
        &mut self,
        resolution: DepthResolution,
        forced_units: Option<MLComputeUnits>,
    ) -> Result<&LoadedDepthModel, DepthError> {
        let already_loaded = self.depth_model.as_ref().is_some_and(|loaded| {
            loaded.resolution == resolution && forced_units.is_none_or(|wanted| loaded.compute_units == wanted)
        });
        if !already_loaded {
            let compiled_path = ensure_compiled_model(&self.registry, ModelComponent::Depth(self.variant))?;
            let fn_name = resolution.function_name();
            let (model, compute_units) = match forced_units {
                Some(units) => (load_mlmodel(&compiled_path, Some(fn_name), units)?, units),
                None => load_mlmodel_with_fallback(&compiled_path, Some(fn_name))?,
            };
            let io = inspect_model_io(&model, &["frame", "image", "input"], &["inverse_depth", "depth", "disparity"])?;
            self.depth_model = Some(LoadedDepthModel { resolution, compute_units, model: SendMlModel(model), io });
        }
        Ok(self.depth_model.as_ref().expect("depth model just loaded"))
    }

    fn ensure_fov_model(&mut self) -> Result<Option<&LoadedFovModel>, DepthError> {
        if self.fov_model.is_some() {
            return Ok(self.fov_model.as_ref());
        }
        if !self.registry.is_installed(ModelComponent::Fov) {
            return Ok(None);
        }
        let compiled_path = ensure_compiled_model(&self.registry, ModelComponent::Fov)?;
        let (model, _) = load_mlmodel_with_fallback(&compiled_path, None)?;
        let io = inspect_model_io(
            &model,
            &["frame", "image", "input"],
            &["fov_deg", "fov", "hfov", "focal_length", "focal"],
        )?;
        self.fov_model = Some(LoadedFovModel { model: SendMlModel(model), io });
        Ok(self.fov_model.as_ref())
    }

    fn resolve_focal_length(
        &mut self,
        image: &LinearRgbImage,
        f_px_hint: Option<f32>,
    ) -> Result<(f32, FocalSource), DepthError> {
        if let Some(f_px) = f_px_hint
            && f_px.is_finite()
            && f_px > 0.0
        {
            return Ok((f_px, FocalSource::Exif));
        }

        if let Some(fov) = self.ensure_fov_model()? {
            let (fov_w, fov_h) = fov.io.input_hw.unwrap_or((DEFAULT_FOV_WIDTH, DEFAULT_FOV_HEIGHT));
            let fov_frame = prepare_letterboxed_tensor(image, fov_w, fov_h);
            let raw_value = run_fov_prediction(&fov.model.0, &fov.io, &fov_frame)?;
            if raw_value.is_finite() && raw_value > 0.0 {
                let source_f_px = interpret_fov_output(raw_value, &fov.io.output_name, &fov_frame, image);
                return Ok((source_f_px, FocalSource::DepthPro2Fov));
            }
        }

        let fallback = focal_35mm_equiv_to_px(DEFAULT_FALLBACK_FOCAL_35MM, image.width, image.height);
        Ok((fallback, FocalSource::FallbackDefault))
    }
}

impl DepthEstimator for CoreMlDepthPro2 {
    fn name(&self) -> &str {
        &self.backend_label
    }

    fn estimate(&mut self, image: &LinearRgbImage, request: &DepthRequest) -> Result<DepthMap, DepthError> {
        if image.width == 0 || image.height == 0 {
            return Err(DepthError::InvalidInput("input image has zero width or height".into()));
        }
        if image.pixels.len() != (image.width as usize) * (image.height as usize) {
            return Err(DepthError::InvalidInput("input image pixel buffer length mismatch".into()));
        }

        let started = Instant::now();
        let (focal_px, focal_source) = self.resolve_focal_length(image, request.f_px_hint)?;

        let (target_w, target_h) = request.resolution.dimensions();
        let frame = prepare_letterboxed_tensor(image, target_w, target_h);

        let (inv_depth, out_w, out_h) = {
            let loaded = self.ensure_depth_model(request.resolution, None)?;
            match run_depth_prediction(&loaded.model.0, &loaded.io, &frame) {
                Ok(out) => out,
                Err(first_err) if loaded.compute_units == MLComputeUnits::All => {
                    // Some macOS/ANE builds fail on stateful MLProgram ops with `All`; fall back to `CPUAndGPU`.
                    let fallback_loaded =
                        self.ensure_depth_model(request.resolution, Some(MLComputeUnits::CPUAndGPU))?;
                    run_depth_prediction(&fallback_loaded.model.0, &fallback_loaded.io, &frame).map_err(
                        |retry_err| {
                            DepthError::CoreMl(format!(
                                "prediction failed on All ({first_err}) and CPUAndGPU ({retry_err})"
                            ))
                        },
                    )?
                }
                Err(err) => return Err(err),
            }
        };

        let f_px_in_out = frame.focal_px_in_tensor(focal_px) * (out_w as f32 / frame.target_width.max(1) as f32);
        let depth_tensor_m = inverse_depth_to_meters(&inv_depth, out_w, f_px_in_out);
        let (depth_unprojected, unproj_w, unproj_h) = unproject_depth_with_dims(&depth_tensor_m, out_w, out_h, &frame);

        let full_meters = if request.guided_upsample {
            let guide_luma = image.luminance_plane();
            let ratio = (image.width.max(image.height) as f32 / unproj_w.max(unproj_h).max(1) as f32).ceil() as usize;
            let radius = (ratio * 4).clamp(6, 20);
            guided_upsample_depth(
                &depth_unprojected,
                unproj_w,
                unproj_h,
                &guide_luma,
                image.width,
                image.height,
                radius,
                1e-3,
            )
        } else {
            resize_plane_bilinear(&depth_unprojected, unproj_w, unproj_h, image.width, image.height)
        };

        let inference_ms = started.elapsed().as_secs_f32() * 1000.0;
        Ok(DepthMap::from_meters(
            image.width,
            image.height,
            full_meters,
            focal_px,
            focal_source,
            self.backend_label.clone(),
            inference_ms,
        ))
    }
}

/// Compiles `<pkg>.mlpackage` into `<pkg>.mlmodelc` on first use and caches it on disk.
fn ensure_compiled_model(registry: &ModelRegistry, component: ModelComponent) -> Result<PathBuf, DepthError> {
    let compiled_path = registry.compiled_path(component);
    if is_valid_compiled_dir(&compiled_path) {
        return Ok(compiled_path);
    }

    if !registry.is_installed(component) {
        return Err(DepthError::ModelNotInstalled(registry.package_path(component)));
    }

    let pkg_path = registry.package_path(component);
    let pkg_url = NSURL::from_directory_path(&pkg_path).ok_or_else(|| {
        DepthError::CoreMl(format!("invalid package path for Core ML compilation: {}", pkg_path.display()))
    })?;

    let (tx, rx) = mpsc::sync_channel::<Result<PathBuf, DepthError>>(1);
    let tx_slot = Mutex::new(Some(tx));
    let handler = RcBlock::new(move |compiled_url: *mut NSURL, error: *mut NSError| {
        let outcome = if !error.is_null() {
            // SAFETY: Core ML guarantees `error` is a valid `NSError` pointer during the callback.
            let err_ref = unsafe { &*error };
            Err(DepthError::CoreMl(format!("Core ML compilation failed: {}", ns_error_message(err_ref))))
        } else if !compiled_url.is_null() {
            // SAFETY: Core ML guarantees `compiled_url` is a valid `NSURL` pointer during the callback.
            let url_ref = unsafe { &*compiled_url };
            url_ref
                .to_file_path()
                .ok_or_else(|| DepthError::CoreMl("compiled Core ML model URL could not be converted to a path".into()))
        } else {
            Err(DepthError::CoreMl("Core ML compilation completed without URL or error".into()))
        };
        if let Ok(mut guard) = tx_slot.lock()
            && let Some(sender) = guard.take()
        {
            let _ = sender.send(outcome);
        }
    });

    // SAFETY: `pkg_url` and `handler` are valid Objective-C objects; Core ML invokes `handler`
    // asynchronously on its own completion queue.
    unsafe {
        MLModel::compileModelAtURL_completionHandler(&pkg_url, &handler);
    }

    let temp_compiled = rx
        .recv()
        .map_err(|_| DepthError::CoreMl("Core ML compilation callback channel closed unexpectedly".into()))??;

    persist_compiled_dir(&temp_compiled, &compiled_path)?;
    Ok(compiled_path)
}

fn load_mlmodel_with_fallback(
    compiled_path: &Path,
    function_name: Option<&str>,
) -> Result<(Retained<MLModel>, MLComputeUnits), DepthError> {
    let candidates = [MLComputeUnits::All, MLComputeUnits::CPUAndGPU, MLComputeUnits::CPUOnly];
    let mut last_err = None;
    for units in candidates {
        match load_mlmodel(compiled_path, function_name, units) {
            Ok(model) => return Ok((model, units)),
            Err(err) => last_err = Some(err),
        }
    }
    Err(last_err.unwrap_or_else(|| DepthError::CoreMl("unable to load Core ML model".into())))
}

fn load_mlmodel(
    compiled_path: &Path,
    function_name: Option<&str>,
    compute_units: MLComputeUnits,
) -> Result<Retained<MLModel>, DepthError> {
    let url = NSURL::from_directory_path(compiled_path)
        .ok_or_else(|| DepthError::CoreMl(format!("invalid compiled model path: {}", compiled_path.display())))?;

    // SAFETY: `MLModelConfiguration::new` and its property setters are standard Core ML APIs.
    let config = unsafe {
        let cfg = MLModelConfiguration::new();
        cfg.setComputeUnits(compute_units);
        if let Some(name) = function_name {
            let ns_name = NSString::from_str(name);
            cfg.setFunctionName(Some(&ns_name));
        }
        cfg
    };

    // SAFETY: `url` points to a compiled `.mlmodelc` directory and `config` is valid.
    unsafe { MLModel::modelWithContentsOfURL_configuration_error(&url, &config) }.map_err(|err| {
        DepthError::CoreMl(format!(
            "failed to load {} (fn={:?}, units={:?}): {}",
            compiled_path.display(),
            function_name,
            compute_units,
            ns_error_message(&err)
        ))
    })
}

fn inspect_model_io(
    model: &MLModel,
    preferred_inputs: &[&str],
    preferred_outputs: &[&str],
) -> Result<ModelIoSpec, DepthError> {
    // SAFETY: `modelDescription` and its dictionary getters return immutable Core ML metadata.
    let desc = unsafe { model.modelDescription() };
    let inputs = unsafe { desc.inputDescriptionsByName() };
    let outputs = unsafe { desc.outputDescriptionsByName() };
    let states = unsafe { desc.stateDescriptionsByName() };

    let (in_keys, in_vals) = inputs.to_vecs();
    let mut in_entries: Vec<(String, Retained<MLFeatureDescription>)> =
        in_keys.into_iter().zip(in_vals).map(|(k, v)| (k.to_string(), v)).collect();
    in_entries.sort_by(|a, b| a.0.cmp(&b.0));

    let (input_name, input_desc) = select_feature(&in_entries, preferred_inputs, true)
        .ok_or_else(|| DepthError::CoreMl("Core ML model has no MultiArray input features".into()))?;

    let (input_data_type, input_rank, input_hw) = unsafe {
        if let Some(constraint) = input_desc.multiArrayConstraint() {
            let dtype = constraint.dataType();
            let shape: Vec<usize> = constraint.shape().to_vec().into_iter().map(|n| n.as_usize()).collect();
            let rank = if shape.len() == 3 { 3 } else { 4 };
            let hw = if shape.len() >= 2 {
                let h = shape[shape.len() - 2] as u32;
                let w = shape[shape.len() - 1] as u32;
                if w > 0 && h > 0 { Some((w, h)) } else { None }
            } else {
                None
            };
            (dtype, rank, hw)
        } else {
            (MLMultiArrayDataType::Float16, 4, None)
        }
    };

    let (out_keys, out_vals) = outputs.to_vecs();
    let mut out_entries: Vec<(String, Retained<MLFeatureDescription>)> =
        out_keys.into_iter().zip(out_vals).map(|(k, v)| (k.to_string(), v)).collect();
    out_entries.sort_by(|a, b| a.0.cmp(&b.0));

    let (output_name, _) = select_feature(&out_entries, preferred_outputs, false)
        .ok_or_else(|| DepthError::CoreMl("Core ML model has no output features".into()))?;

    Ok(ModelIoSpec { input_name, input_data_type, input_rank, input_hw, output_name, is_stateful: !states.is_empty() })
}

fn select_feature<'a>(
    entries: &'a [(String, Retained<MLFeatureDescription>)],
    preferred_names: &[&str],
    require_multi_array: bool,
) -> Option<(String, &'a Retained<MLFeatureDescription>)> {
    let matches_type = |desc: &MLFeatureDescription| -> bool {
        if !require_multi_array {
            return true;
        }
        // SAFETY: Reading `type` property on an immutable `MLFeatureDescription`.
        unsafe { desc.r#type() == MLFeatureType::MultiArray }
    };

    // 1. Exact case-insensitive match in preference order.
    for &wanted in preferred_names {
        if let Some((name, desc)) = entries.iter().find(|(n, d)| n.eq_ignore_ascii_case(wanted) && matches_type(d)) {
            return Some((name.clone(), desc));
        }
    }
    // 2. Substring match in preference order.
    for &wanted in preferred_names {
        let lower_wanted = wanted.to_ascii_lowercase();
        if let Some((name, desc)) =
            entries.iter().find(|(n, d)| n.to_ascii_lowercase().contains(&lower_wanted) && matches_type(d))
        {
            return Some((name.clone(), desc));
        }
    }
    // 3. Fallback to first matching feature.
    entries.iter().find(|(_, d)| matches_type(d)).map(|(n, d)| (n.clone(), d))
}

fn run_depth_prediction(
    model: &MLModel,
    io: &ModelIoSpec,
    frame: &PreparedFrame,
) -> Result<(Vec<f32>, u32, u32), DepthError> {
    let input_array = build_input_multi_array(frame, io.input_data_type, io.input_rank)?;
    let provider = build_feature_provider(&io.input_name, &input_array)?;
    let provider_proto: &ProtocolObject<dyn MLFeatureProvider> = ProtocolObject::from_ref(&*provider);

    // Allocate a fresh `MLState` per still photo (also works cleanly for stateless models per Core ML docs).
    let output_provider = unsafe {
        let state = model.newState();
        model.predictionFromFeatures_usingState_error(provider_proto, &state)
    }
    .map_err(|err| DepthError::CoreMl(format!("Core ML depth prediction failed: {}", ns_error_message(&err))))?;

    let out_key = NSString::from_str(&io.output_name);
    let out_val = unsafe { output_provider.featureValueForName(&out_key) }
        .ok_or_else(|| DepthError::CoreMl(format!("Core ML output missing expected feature '{}'", io.output_name)))?;

    let out_array = unsafe { out_val.multiArrayValue() }
        .ok_or_else(|| DepthError::CoreMl(format!("Core ML output '{}' is not an MLMultiArray", io.output_name)))?;

    read_depth_multi_array(&out_array)
}

fn run_fov_prediction(model: &MLModel, io: &ModelIoSpec, frame: &PreparedFrame) -> Result<f32, DepthError> {
    let input_array = build_input_multi_array(frame, io.input_data_type, io.input_rank)?;
    let provider = build_feature_provider(&io.input_name, &input_array)?;
    let provider_proto: &ProtocolObject<dyn MLFeatureProvider> = ProtocolObject::from_ref(&*provider);

    let output_provider = unsafe {
        if io.is_stateful {
            let state = model.newState();
            model.predictionFromFeatures_usingState_error(provider_proto, &state)
        } else {
            model.predictionFromFeatures_error(provider_proto)
        }
    }
    .map_err(|err| DepthError::CoreMl(format!("Core ML FOV prediction failed: {}", ns_error_message(&err))))?;

    let out_key = NSString::from_str(&io.output_name);
    let out_val = unsafe { output_provider.featureValueForName(&out_key) }.ok_or_else(|| {
        DepthError::CoreMl(format!("Core ML FOV output missing expected feature '{}'", io.output_name))
    })?;

    read_scalar_feature_value(&out_val)
}

fn build_input_multi_array(
    frame: &PreparedFrame,
    requested_dtype: MLMultiArrayDataType,
    rank: usize,
) -> Result<Retained<MLMultiArray>, DepthError> {
    let dtype = match requested_dtype {
        MLMultiArrayDataType::Float32 => MLMultiArrayDataType::Float32,
        _ => MLMultiArrayDataType::Float16,
    };

    let shape_nums: Vec<Retained<NSNumber>> = if rank == 3 {
        vec![
            NSNumber::new_usize(3),
            NSNumber::new_usize(frame.target_height as usize),
            NSNumber::new_usize(frame.target_width as usize),
        ]
    } else {
        vec![
            NSNumber::new_usize(1),
            NSNumber::new_usize(3),
            NSNumber::new_usize(frame.target_height as usize),
            NSNumber::new_usize(frame.target_width as usize),
        ]
    };
    let shape = NSArray::from_retained_slice(&shape_nums);

    // SAFETY: `shape` contains strictly positive dimensions and `dtype` is Float16 or Float32.
    let array = unsafe { MLMultiArray::initWithShape_dataType_error(MLMultiArray::alloc(), &shape, dtype) }
        .map_err(|err| DepthError::CoreMl(format!("MLMultiArray creation failed: {}", ns_error_message(&err))))?;

    let h = frame.target_height as usize;
    let w = frame.target_width as usize;
    let src = &frame.nchw_f16;
    let write_result: RefCell<Result<(), DepthError>> = RefCell::new(Ok(()));

    let block =
        StackBlock::new(|ptr: NonNull<c_void>, size_bytes: NSInteger, strides_ptr: NonNull<NSArray<NSNumber>>| {
            let res = (|| -> Result<(), DepthError> {
                if size_bytes <= 0 {
                    return Err(DepthError::CoreMl("input MLMultiArray reported zero buffer size".into()));
                }
                // SAFETY: Core ML passes a valid `NSArray<NSNumber>` strides reference inside the handler.
                let strides: Vec<usize> =
                    unsafe { strides_ptr.as_ref() }.to_vec().into_iter().map(|n| n.as_usize()).collect();
                if strides.len() < 3 {
                    return Err(DepthError::CoreMl(format!("unexpected input tensor rank: {}", strides.len())));
                }
                let s_c = strides[strides.len() - 3];
                let s_h = strides[strides.len() - 2];
                let s_w = strides[strides.len() - 1];
                let max_idx = 2usize
                    .saturating_mul(s_c)
                    .saturating_add(h.saturating_sub(1).saturating_mul(s_h))
                    .saturating_add(w.saturating_sub(1).saturating_mul(s_w));

                let total_bytes = size_bytes as usize;
                let plane_len = h * w;
                let contiguous = s_w == 1 && s_h == w && s_c == plane_len;

                match dtype {
                    MLMultiArrayDataType::Float16 => {
                        let capacity = total_bytes / std::mem::size_of::<u16>();
                        if max_idx >= capacity {
                            return Err(DepthError::CoreMl("input Float16 MLMultiArray buffer too small".into()));
                        }
                        let base = ptr.as_ptr().cast::<u16>();
                        if contiguous {
                            for (i, &val) in src.iter().enumerate() {
                                // SAFETY: `i <= max_idx < capacity`, written within Core ML's mutable buffer.
                                unsafe { base.add(i).write_unaligned(val.to_bits()) };
                            }
                        } else {
                            for c in 0..3 {
                                let src_c = c * plane_len;
                                let dst_c = c * s_c;
                                for y in 0..h {
                                    let src_y = src_c + y * w;
                                    let dst_y = dst_c + y * s_h;
                                    for x in 0..w {
                                        let bits = src[src_y + x].to_bits();
                                        // SAFETY: `dst_y + x * s_w <= max_idx < capacity`.
                                        unsafe { base.add(dst_y + x * s_w).write_unaligned(bits) };
                                    }
                                }
                            }
                        }
                    }
                    MLMultiArrayDataType::Float32 => {
                        let capacity = total_bytes / std::mem::size_of::<f32>();
                        if max_idx >= capacity {
                            return Err(DepthError::CoreMl("input Float32 MLMultiArray buffer too small".into()));
                        }
                        let base = ptr.as_ptr().cast::<f32>();
                        if contiguous {
                            for (i, &val) in src.iter().enumerate() {
                                // SAFETY: `i <= max_idx < capacity`, written within Core ML's mutable buffer.
                                unsafe { base.add(i).write_unaligned(val.to_f32()) };
                            }
                        } else {
                            for c in 0..3 {
                                let src_c = c * plane_len;
                                let dst_c = c * s_c;
                                for y in 0..h {
                                    let src_y = src_c + y * w;
                                    let dst_y = dst_c + y * s_h;
                                    for x in 0..w {
                                        let v = src[src_y + x].to_f32();
                                        // SAFETY: `dst_y + x * s_w <= max_idx < capacity`.
                                        unsafe { base.add(dst_y + x * s_w).write_unaligned(v) };
                                    }
                                }
                            }
                        }
                    }
                    _ => return Err(DepthError::CoreMl("unsupported Core ML input data type".into())),
                }
                Ok(())
            })();
            *write_result.borrow_mut() = res;
        });

    // SAFETY: `getMutableBytesWithHandler` executes `block` synchronously while locking the buffer.
    unsafe { array.getMutableBytesWithHandler(&block) };
    write_result.into_inner()?;
    Ok(array)
}

fn build_feature_provider(
    input_name: &str,
    multi_array: &MLMultiArray,
) -> Result<Retained<MLDictionaryFeatureProvider>, DepthError> {
    let key = NSString::from_str(input_name);
    // SAFETY: `multi_array` is a valid initialized `MLMultiArray`.
    let value = unsafe { MLFeatureValue::featureValueWithMultiArray(multi_array) };
    // SAFETY: Every Objective-C class instance (`MLFeatureValue`) is layout-compatible with `AnyObject`.
    let any_val: &AnyObject = unsafe { &*Retained::as_ptr(&value).cast::<AnyObject>() };
    let dict = NSDictionary::<NSString, AnyObject>::from_slices(&[&*key], &[any_val]);

    // SAFETY: `dict` maps `NSString` keys to `MLFeatureValue` objects.
    unsafe { MLDictionaryFeatureProvider::initWithDictionary_error(MLDictionaryFeatureProvider::alloc(), &dict) }
        .map_err(|err| DepthError::CoreMl(format!("failed to create feature provider: {}", ns_error_message(&err))))
}

fn read_depth_multi_array(array: &MLMultiArray) -> Result<(Vec<f32>, u32, u32), DepthError> {
    // SAFETY: Reading immutable shape, strides, and dataType properties on output `MLMultiArray`.
    let (dtype, shape, strides) = unsafe {
        let dtype = array.dataType();
        let shape: Vec<usize> = array.shape().to_vec().into_iter().map(|n| n.as_usize()).collect();
        let strides: Vec<usize> = array.strides().to_vec().into_iter().map(|n| n.as_usize()).collect();
        (dtype, shape, strides)
    };

    if shape.len() < 2 || strides.len() != shape.len() {
        return Err(DepthError::CoreMl(format!("unexpected depth output shape: {shape:?}")));
    }

    let out_h = shape[shape.len() - 2];
    let out_w = shape[shape.len() - 1];
    if out_h == 0 || out_w == 0 {
        return Err(DepthError::CoreMl(format!("empty depth output shape: {shape:?}")));
    }
    let s_h = strides[strides.len() - 2];
    let s_w = strides[strides.len() - 1];
    let max_idx =
        out_h.saturating_sub(1).saturating_mul(s_h).saturating_add(out_w.saturating_sub(1).saturating_mul(s_w));

    let read_result: RefCell<Result<Vec<f32>, DepthError>> =
        RefCell::new(Err(DepthError::CoreMl("Core ML read handler was not invoked".into())));

    let block = StackBlock::new(|ptr: NonNull<c_void>, size_bytes: NSInteger| {
        let res = (|| -> Result<Vec<f32>, DepthError> {
            if size_bytes <= 0 {
                return Err(DepthError::CoreMl("output MLMultiArray reported zero buffer size".into()));
            }
            let total_bytes = size_bytes as usize;
            let mut out = Vec::with_capacity(out_h * out_w);

            match dtype {
                MLMultiArrayDataType::Float16 => {
                    let capacity = total_bytes / std::mem::size_of::<u16>();
                    if max_idx >= capacity {
                        return Err(DepthError::CoreMl("output Float16 MLMultiArray buffer too small".into()));
                    }
                    let base = ptr.as_ptr().cast::<u16>();
                    for y in 0..out_h {
                        let row_off = y * s_h;
                        for x in 0..out_w {
                            // SAFETY: `row_off + x * s_w <= max_idx < capacity`.
                            let bits = unsafe { base.add(row_off + x * s_w).read_unaligned() };
                            out.push(f16::from_bits(bits).to_f32());
                        }
                    }
                }
                MLMultiArrayDataType::Float32 => {
                    let capacity = total_bytes / std::mem::size_of::<f32>();
                    if max_idx >= capacity {
                        return Err(DepthError::CoreMl("output Float32 MLMultiArray buffer too small".into()));
                    }
                    let base = ptr.as_ptr().cast::<f32>();
                    for y in 0..out_h {
                        let row_off = y * s_h;
                        for x in 0..out_w {
                            // SAFETY: `row_off + x * s_w <= max_idx < capacity`.
                            out.push(unsafe { base.add(row_off + x * s_w).read_unaligned() });
                        }
                    }
                }
                MLMultiArrayDataType::Float64 => {
                    let capacity = total_bytes / std::mem::size_of::<f64>();
                    if max_idx >= capacity {
                        return Err(DepthError::CoreMl("output Float64 MLMultiArray buffer too small".into()));
                    }
                    let base = ptr.as_ptr().cast::<f64>();
                    for y in 0..out_h {
                        let row_off = y * s_h;
                        for x in 0..out_w {
                            // SAFETY: `row_off + x * s_w <= max_idx < capacity`.
                            out.push(unsafe { base.add(row_off + x * s_w).read_unaligned() } as f32);
                        }
                    }
                }
                other => {
                    return Err(DepthError::CoreMl(format!("unsupported depth output data type: {other:?}")));
                }
            }
            Ok(out)
        })();
        *read_result.borrow_mut() = res;
    });

    // SAFETY: `getBytesWithHandler` runs `block` synchronously while locking the backing buffer.
    unsafe { array.getBytesWithHandler(&block) };
    let data = read_result.into_inner()?;
    Ok((data, out_w as u32, out_h as u32))
}

fn read_scalar_feature_value(val: &MLFeatureValue) -> Result<f32, DepthError> {
    // SAFETY: Reading feature type and typed scalar accessor on an `MLFeatureValue`.
    let ftype = unsafe { val.r#type() };
    match ftype {
        MLFeatureType::Double => Ok(unsafe { val.doubleValue() } as f32),
        MLFeatureType::Int64 => Ok(unsafe { val.int64Value() } as f32),
        MLFeatureType::MultiArray => {
            let array = unsafe { val.multiArrayValue() }
                .ok_or_else(|| DepthError::CoreMl("FOV MultiArray output was nil".into()))?;
            let dtype = unsafe { array.dataType() };
            let read_result: RefCell<Result<f32, DepthError>> =
                RefCell::new(Err(DepthError::CoreMl("FOV read handler was not invoked".into())));

            let block = StackBlock::new(|ptr: NonNull<c_void>, size_bytes: NSInteger| {
                let res = (|| -> Result<f32, DepthError> {
                    if size_bytes <= 0 {
                        return Err(DepthError::CoreMl("FOV output MultiArray is empty".into()));
                    }
                    let total_bytes = size_bytes as usize;
                    match dtype {
                        MLMultiArrayDataType::Float16 if total_bytes >= 2 => {
                            let bits = unsafe { ptr.as_ptr().cast::<u16>().read_unaligned() };
                            Ok(f16::from_bits(bits).to_f32())
                        }
                        MLMultiArrayDataType::Float32 if total_bytes >= 4 => {
                            Ok(unsafe { ptr.as_ptr().cast::<f32>().read_unaligned() })
                        }
                        MLMultiArrayDataType::Float64 if total_bytes >= 8 => {
                            Ok(unsafe { ptr.as_ptr().cast::<f64>().read_unaligned() } as f32)
                        }
                        other => Err(DepthError::CoreMl(format!("unsupported FOV output data type: {other:?}"))),
                    }
                })();
                *read_result.borrow_mut() = res;
            });

            unsafe { array.getBytesWithHandler(&block) };
            read_result.into_inner()
        }
        other => Err(DepthError::CoreMl(format!("unsupported FOV feature type: {other:?}"))),
    }
}

/// Converts the raw FOV model scalar (degrees, radians, or tensor focal pixels) into source `f_px`.
fn interpret_fov_output(raw_value: f32, output_name: &str, fov_frame: &PreparedFrame, image: &LinearRgbImage) -> f32 {
    let lower = output_name.to_ascii_lowercase();
    let tensor_f_px = if lower.contains("focal") || raw_value > 160.0 {
        raw_value
    } else if raw_value <= 3.1 && !lower.contains("deg") {
        let half_rad = (raw_value.clamp(0.14, 2.75)) * 0.5;
        0.5 * (fov_frame.target_width as f32) / half_rad.tan()
    } else {
        let half_rad = raw_value.clamp(8.0, 150.0).to_radians() * 0.5;
        0.5 * (fov_frame.target_width as f32) / half_rad.tan()
    };

    let source_f_px = fov_frame.focal_px_from_tensor(tensor_f_px);
    let min_f = focal_35mm_equiv_to_px(10.0, image.width, image.height);
    let max_f = focal_35mm_equiv_to_px(400.0, image.width, image.height);
    source_f_px.clamp(min_f, max_f)
}

fn ns_error_message(err: &NSError) -> String {
    err.localizedDescription().to_string()
}

fn is_valid_compiled_dir(path: &Path) -> bool {
    path.is_dir() && fs::read_dir(path).is_ok_and(|mut it| it.next().is_some())
}

fn persist_compiled_dir(temp_dir: &Path, final_dir: &Path) -> Result<(), DepthError> {
    if let Some(parent) = final_dir.parent() {
        fs::create_dir_all(parent)?;
    }
    let mut stage_os = final_dir.as_os_str().to_os_string();
    stage_os.push(".compiling");
    let stage_dir = PathBuf::from(stage_os);
    if stage_dir.exists() {
        let _ = fs::remove_dir_all(&stage_dir);
    }

    if fs::rename(temp_dir, &stage_dir).is_err() {
        copy_dir_recursive(temp_dir, &stage_dir)?;
        let _ = fs::remove_dir_all(temp_dir);
    }

    if final_dir.exists() {
        fs::remove_dir_all(final_dir)?;
    }
    fs::rename(&stage_dir, final_dir)?;
    Ok(())
}

fn copy_dir_recursive(src: &Path, dst: &Path) -> Result<(), DepthError> {
    fs::create_dir_all(dst)?;
    for entry in fs::read_dir(src)? {
        let entry = entry?;
        let src_path = entry.path();
        let dst_path = dst.join(entry.file_name());
        if entry.file_type()?.is_dir() {
            copy_dir_recursive(&src_path, &dst_path)?;
        } else {
            fs::copy(&src_path, &dst_path)?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use eriscamera_image::{ColorSpace, LinearRgbImage};

    use super::*;

    #[test]
    fn multi_array_f16_f32_and_feature_provider_round_trip() {
        let mut img = LinearRgbImage::zeros(16, 12, ColorSpace::LinearSrgb);
        for y in 0..12 {
            for x in 0..16 {
                img.set(x, y, [x as f32 / 15.0, y as f32 / 11.0, 0.5]);
            }
        }
        let frame = prepare_letterboxed_tensor(&img, 16, 12);

        for (dtype, rank) in [
            (MLMultiArrayDataType::Float16, 4usize),
            (MLMultiArrayDataType::Float32, 4usize),
            (MLMultiArrayDataType::Float16, 3usize),
        ] {
            let arr = build_input_multi_array(&frame, dtype, rank).unwrap();
            let provider = build_feature_provider("frame", &arr).unwrap();
            let proto: &ProtocolObject<dyn MLFeatureProvider> = ProtocolObject::from_ref(&*provider);
            let fetched = unsafe { proto.featureValueForName(&NSString::from_str("frame")) }.unwrap();
            let fetched_arr = unsafe { fetched.multiArrayValue() }.unwrap();
            let shape: Vec<usize> = unsafe { fetched_arr.shape() }.to_vec().into_iter().map(|n| n.as_usize()).collect();
            if rank == 4 {
                assert_eq!(shape, vec![1, 3, 12, 16]);
            } else {
                assert_eq!(shape, vec![3, 12, 16]);
            }
        }
    }

    #[test]
    fn read_depth_multi_array_respects_padded_strides_and_dtypes() {
        // Construct a 2D Float16 MLMultiArray with shape [4, 5] and padded row stride [8, 1]
        // (simulating ANE row alignment padding).
        let shape = NSArray::from_retained_slice(&[NSNumber::new_usize(4), NSNumber::new_usize(5)]);
        let strides = NSArray::from_retained_slice(&[NSNumber::new_usize(8), NSNumber::new_usize(1)]);
        let arr = unsafe {
            MLMultiArray::initWithShape_dataType_strides(
                MLMultiArray::alloc(),
                &shape,
                MLMultiArrayDataType::Float16,
                &strides,
            )
        };

        let fill_block =
            StackBlock::new(|ptr: NonNull<c_void>, _size_bytes: NSInteger, s_ptr: NonNull<NSArray<NSNumber>>| {
                let s: Vec<usize> = unsafe { s_ptr.as_ref() }.to_vec().into_iter().map(|n| n.as_usize()).collect();
                let base = ptr.as_ptr().cast::<u16>();
                for y in 0..4 {
                    for x in 0..5 {
                        let val = f16::from_f32((y * 10 + x) as f32 + 0.5);
                        unsafe { base.add(y * s[0] + x * s[1]).write_unaligned(val.to_bits()) };
                    }
                }
            });
        unsafe { arr.getMutableBytesWithHandler(&fill_block) };

        let (vals, out_w, out_h) = read_depth_multi_array(&arr).unwrap();
        assert_eq!((out_w, out_h), (5, 4));
        for y in 0..4 {
            for x in 0..5 {
                let expected = (y * 10 + x) as f32 + 0.5;
                assert!((vals[y * 5 + x] - expected).abs() < 1e-2);
            }
        }

        // Also test scalar feature values (Double + Float32 MultiArray).
        let dbl_val = unsafe { MLFeatureValue::featureValueWithDouble(64.5) };
        assert!((read_scalar_feature_value(&dbl_val).unwrap() - 64.5).abs() < 1e-4);

        let scalar_shape = NSArray::from_retained_slice(&[NSNumber::new_usize(1)]);
        let scalar_arr = unsafe {
            MLMultiArray::initWithShape_dataType_error(
                MLMultiArray::alloc(),
                &scalar_shape,
                MLMultiArrayDataType::Float32,
            )
        }
        .unwrap();
        let write_scalar = StackBlock::new(|ptr: NonNull<c_void>, _size: NSInteger, _s: NonNull<NSArray<NSNumber>>| {
            unsafe { ptr.as_ptr().cast::<f32>().write_unaligned(58.25) };
        });
        unsafe { scalar_arr.getMutableBytesWithHandler(&write_scalar) };
        let arr_val = unsafe { MLFeatureValue::featureValueWithMultiArray(&scalar_arr) };
        assert!((read_scalar_feature_value(&arr_val).unwrap() - 58.25).abs() < 1e-4);
    }

    #[test]
    fn interpret_fov_output_handles_degrees_radians_and_portrait() {
        // 16:9 image with 60° horizontal FOV -> f_px = 0.5 * 1920 / tan(30°) = 1662.77.
        let img = LinearRgbImage::zeros(1920, 1080, ColorSpace::LinearSrgb);
        let fov_frame = prepare_letterboxed_tensor(&img, 896, 512);
        let f_deg = interpret_fov_output(60.0, "fov_deg", &fov_frame, &img);
        let f_rad = interpret_fov_output(60.0f32.to_radians(), "hfov", &fov_frame, &img);
        let expected = 0.5 * 1920.0 / 30.0f32.to_radians().tan();
        assert!((f_deg - expected).abs() < 5.0, "f_deg={f_deg} vs {expected}");
        assert!((f_rad - expected).abs() < 5.0, "f_rad={f_rad} vs {expected}");
    }
}
