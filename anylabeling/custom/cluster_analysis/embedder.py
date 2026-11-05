"""DINOv2 ONNX feature extractor.

A loaded ONNX session is wrapped behind a small numpy interface.  Tests
inject a fake session, so neither the tests nor the configuration page
need a real model.  onnxruntime itself is imported lazily by the
default session factory, inside the function body.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional

import numpy as np

from . import config, types

__all__ = ["DinoV2Embedder", "SessionFactory"]

#: Injected session factory signature: (model_path, device) -> session.
SessionFactory = Callable[[str, str], Any]

#: Fallback probe size when the session does not pin the input size.
_DEFAULT_INPUT_SIZE = 224


def _default_session_factory(model_path: str, device: str):
    """Create the upstream ONNX session used by the feature extractor.

    Args:
        model_path: Local ONNX file path.
        device: "cpu" or "gpu".

    Returns:
        An OnnxBaseModel compatible session.
    """

    from anylabeling.services.auto_labeling.engines import OnnxBaseModel

    return OnnxBaseModel(model_path, device_type=device)


def _as_output_list(raw) -> List[np.ndarray]:
    """Return model outputs as a list of numpy arrays."""

    if raw is None:
        return []
    if isinstance(raw, dict):
        values = list(raw.values())
    elif isinstance(raw, (list, tuple)):
        values = list(raw)
    else:
        values = [raw]
    outputs = []
    for value in values:
        if value is None:
            continue
        try:
            outputs.append(np.asarray(value))
        except Exception:
            continue
    return outputs


class DinoV2Embedder:
    """Extract L2 normalized CLS features with one DINOv2 ONNX model."""

    def __init__(
        self,
        model_path: str,
        variant: config.ModelVariant,
        device: str = "cpu",
        session_factory: Optional[SessionFactory] = None,
    ) -> None:
        """Load the ONNX session of one model variant.

        Args:
            model_path: Local ONNX file path.
            variant: Registry entry the file belongs to.
            device: "cpu" or "gpu"; a failed GPU session falls back to
                CPU and records a warning.
            session_factory: Optional injected factory with signature
                (model_path, device) -> session.
        """

        self.model_path = str(model_path)
        self.variant = variant
        self.device = str(device or "cpu").strip().lower()
        if self.device not in config.DEVICES:
            self.device = "cpu"
        self.warnings: List[str] = []
        self._factory = session_factory or _default_session_factory
        self.session = self._create_session()

    # ------------------------------------------------------- properties
    @property
    def dim(self) -> int:
        """Return the feature dimension of the loaded variant."""

        return int(self.variant.dim)

    # --------------------------------------------------------- creation
    def _create_session(self):
        """Create the ONNX session, falling back from GPU to CPU."""

        try:
            return self._factory(self.model_path, self.device)
        except Exception as error:
            if self.device != "gpu":
                raise types.ClusterError(
                    "无法创建 ONNX 推理会话：{}；"
                    "请确认模型文件完整、onnxruntime 已安装".format(error)
                ) from error
            self.warnings.append(
                "GPU 推理不可用，已回退到 CPU：{}".format(error)
            )
            self.device = "cpu"
            try:
                return self._factory(self.model_path, "cpu")
            except Exception as cpu_error:
                raise types.ClusterError(
                    "无法创建 ONNX 推理会话（GPU 回退 CPU 也失败）："
                    "{}".format(cpu_error)
                ) from cpu_error

    # -------------------------------------------------------- signature
    def _input_names(self) -> List[str]:
        """Return the declared model input names."""

        getter = getattr(self.session, "get_input_name", None)
        if getter is None:
            return []
        try:
            raw = getter()
        except Exception:
            return []
        if isinstance(raw, str):
            return [raw]
        try:
            return [str(item) for item in raw]
        except TypeError:
            return []

    def _output_names(self) -> List[str]:
        """Return the declared model output names."""

        getter = getattr(self.session, "get_output_name", None)
        if getter is None:
            return []
        try:
            raw = getter()
        except Exception:
            return []
        if isinstance(raw, str):
            return [raw]
        try:
            return [str(item) for item in raw]
        except TypeError:
            return []

    def _input_shape(self) -> List[Any]:
        """Return the declared input shape, or an empty list."""

        getter = getattr(self.session, "get_input_shape", None)
        if getter is None:
            return []
        try:
            return list(getter())
        except Exception:
            return []

    def _input_dtype(self) -> Optional[str]:
        """Return the ONNX input type string when it is observable."""

        ort_session = getattr(self.session, "ort_session", None)
        if ort_session is None:
            return None
        try:
            return str(ort_session.get_inputs()[0].type)
        except Exception:
            return None

    def _probe_input_size(self) -> int:
        """Return a square probe size accepted by the session."""

        shape = self._input_shape()
        candidates = []
        if len(shape) == 4:
            candidates = [shape[2], shape[3]]
        for candidate in candidates:
            if isinstance(candidate, int) and candidate in config.INPUT_SIZES:
                return int(candidate)
        for candidate in candidates:
            if (
                isinstance(candidate, int)
                and candidate > 0
                and candidate % 14 == 0
            ):
                return int(candidate)
        return _DEFAULT_INPUT_SIZE

    def _probe_forward(self) -> List[np.ndarray]:
        """Run one zero batch through the session to inspect outputs."""

        size = self._probe_input_size()
        blob = np.zeros((1, 3, size, size), np.float32)
        try:
            raw = self.session.get_ort_inference(blob=blob)
        except types.ClusterError:
            raise
        except Exception as error:
            raise types.ModelMismatchError(
                "模型无法完成一次 {0}x{0} 前向推理：{1}；"
                "请确认所选模型是 DINOv2 ONNX 导出，输入为 "
                "(N,3,H,W) float32".format(size, error)
            ) from error
        return _as_output_list(raw)

    # ---------------------------------------------------------- public
    def validate(self) -> Dict[str, Any]:
        """Check that the session is a DINOv2 feature extractor.

        The check inspects the declared input (single, rank 4, three
        channels, float32) and runs one probe batch to confirm that an
        output carries a rank 3 token tensor with the registered feature
        dimension.

        Returns:
            The describe() snapshot of the model.

        Raises:
            types.ModelMismatchError: when the model is not a matching
                DINOv2 feature extractor.
        """

        names = self._input_names()
        if len(names) != 1:
            raise types.ModelMismatchError(
                "模型输入数量不符：期望 1 个 (N,3,H,W) 输入，实际 {} 个"
                "（{}）；请选择 DINOv2 特征提取 ONNX".format(
                    len(names), "、".join(names) or "无"
                )
            )
        shape = self._input_shape()
        if len(shape) != 4:
            raise types.ModelMismatchError(
                "模型输入维度不符：期望 4 维 (N,3,H,W)，实际形状 {}；"
                "请重新选择 DINOv2 ONNX".format(shape)
            )
        channels = shape[1]
        if isinstance(channels, int) and channels != 3:
            raise types.ModelMismatchError(
                "模型输入通道数不符：期望 3，实际 {}；"
                "请重新选择 RGB 输入的 DINOv2 ONNX".format(channels)
            )
        dtype = self._input_dtype()
        if dtype is not None:
            normalized = (
                dtype.replace("tensor(", "").replace(")", "").strip().lower()
            )
            if normalized not in ("float", "float32"):
                raise types.ModelMismatchError(
                    "模型输入数据类型不符：期望 float32，实际 {}；"
                    "请选择 FP32 导出的 DINOv2 ONNX（INT8 变体需用"
                    "对应的量化模型）".format(dtype)
                )
        outputs = self._probe_forward()
        rank_three = [item for item in outputs if item.ndim == 3]
        if not rank_three:
            shapes = [list(item.shape) for item in outputs]
            raise types.ModelMismatchError(
                "模型输出中没有 3 维 token 张量，实际输出 {}；"
                "请选择 DINOv2 特征提取 ONNX".format(shapes)
            )
        if not any(int(item.shape[-1]) == self.dim for item in rank_three):
            dims = sorted({int(item.shape[-1]) for item in rank_three})
            raise types.ModelMismatchError(
                "模型特征维度不符：所选变体期望 {} 维，实际输出 {}；"
                "请选择与变体匹配的模型".format(self.dim, dims)
            )
        return self.describe()

    def embed_batch(self, patches: np.ndarray) -> np.ndarray:
        """Extract L2 normalized CLS features of one patch batch.

        Args:
            patches: (N, 3, H, W) float32 tensor of normalized patches.

        Returns:
            The (N, dim) float32, L2 normalized feature matrix.

        Raises:
            types.ClusterError: when the batch shape is invalid or the
                model returns an unusable output.
            types.ModelMismatchError: when the output dimension differs
                from the registered variant dimension.
        """

        array = np.asarray(patches, dtype=np.float32)
        if array.ndim != 4 or array.shape[1] != 3:
            raise types.ClusterError(
                "特征提取输入必须是 (N,3,H,W) 张量，实际形状 {}".format(
                    array.shape
                )
            )
        count = int(array.shape[0])
        if count == 0:
            return np.zeros((0, self.dim), np.float32)
        array = np.ascontiguousarray(array, dtype=np.float32)
        try:
            raw = self.session.get_ort_inference(blob=array)
        except types.ClusterError:
            raise
        except Exception as error:
            raise types.ClusterError(
                "模型推理失败：{}；请确认模型文件完整且输入尺寸"
                "与导出时一致".format(error)
            ) from error
        outputs = _as_output_list(raw)
        chosen = None
        for output in outputs:
            if output.ndim == 3 and int(output.shape[-1]) == self.dim:
                chosen = output
                break
        if chosen is None:
            for output in outputs:
                if output.ndim == 3:
                    chosen = output
                    break
        if chosen is None:
            raise types.ClusterError(
                "模型输出中没有 3 维特征张量，无法提取 CLS 特征"
            )
        if int(chosen.shape[0]) != count:
            raise types.ClusterError(
                "模型输出行数 {} 与输入批大小 {} 不一致".format(
                    int(chosen.shape[0]), count
                )
            )
        if int(chosen.shape[-1]) != self.dim:
            raise types.ModelMismatchError(
                "模型输出维度 {} 与所选变体的 {} 维不符；"
                "请选择与变体匹配的模型".format(
                    int(chosen.shape[-1]), self.dim
                )
            )
        features = np.ascontiguousarray(
            chosen[:, 0, :], dtype=np.float32
        )
        norms = np.linalg.norm(features, axis=1, keepdims=True)
        norms = np.where(norms < 1e-12, 1.0, norms).astype(np.float32)
        return np.ascontiguousarray(features / norms, dtype=np.float32)

    def describe(self) -> Dict[str, Any]:
        """Return a JSON friendly snapshot of the loaded model."""

        names = self._input_names()
        return {
            "variant": self.variant.key,
            "dim": self.dim,
            "registers": int(self.variant.num_registers),
            "device": self.device,
            "input_name": names[0] if names else "",
            "output_names": self._output_names(),
        }
