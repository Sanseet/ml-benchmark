from onnxruntime.quantization import quantize_dynamic, QuantType
import os

os.makedirs("models", exist_ok=True)

quantize_dynamic(
    "models/iris_rf.onnx",
    "models/iris_rf_int8.onnx",
    weight_type=QuantType.QUInt8
)
print("INT8 model saved to models/iris_rf_int8.onnx")
