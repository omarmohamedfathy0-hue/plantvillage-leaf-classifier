"""Run local inference using a trusted checkpoint. No weights are downloaded."""
import argparse
from pathlib import Path

import torch
from torch import nn
from torchvision import transforms

DEFAULT_WEIGHTS = Path("artifacts/plantvillage-leaf-classifier/best.pt")
PREPROCESS = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.ToTensor(),
    transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
])
# The original 15-class deployment used this exact folder order.
LEGACY_LABELS = [
    "Pepper__bell___Bacterial_spot",
    "Pepper__bell___healthy",
    "Potato___Early_blight",
    "Potato___Late_blight",
    "Potato___healthy",
    "Tomato_Bacterial_spot",
    "Tomato_Early_blight",
    "Tomato_Late_blight",
    "Tomato_Leaf_Mold",
    "Tomato_Septoria_leaf_spot",
    "Tomato_Spider_mites_Two_spotted_spide",
    "Tomato_Target_Spot",
    "Tomato_Tomato_YellowLeaf__Curl_Virus",
    "Tomato_Tomato_mosaic_virus",
    "Tomato_healthy"
]


class PlantDiseaseCNN(nn.Module):
    def __init__(self, num_classes):
        super(PlantDiseaseCNN, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 8 * 8, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        return self.classifier(x)


def load_predictor(path):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}. Train the notebook or provide --weights.")
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(saved, dict):
        raise ValueError("Expected a checkpoint dictionary.")
    if "state_dict" in saved:
        labels = saved.get("classes")
        if (not isinstance(labels, (tuple, list)) or len(labels) < 2
                or not all(isinstance(x, str) and x.strip() for x in labels)
                or len(set(labels)) != len(labels)):
            raise ValueError("Checkpoint must include distinct class names in training order.")
        state = saved["state_dict"]
    elif path.name == "plant_disease_model.pth":
        labels, state = LEGACY_LABELS, saved
    else:
        raise ValueError("Expected the notebook checkpoint with its class names.")
    model = PlantDiseaseCNN(len(labels))
    model.load_state_dict(state)
    model.eval()

    @torch.inference_mode()
    def predict(image):
        if image is None:
            return {}
        tensor = PREPROCESS(image.convert("RGB")).unsqueeze(0)
        scores = model(tensor)[0].softmax(dim=0)
        if not torch.isfinite(scores).all():
            raise ValueError("Non-finite output. Check the supplied weights.")
        return dict(zip(labels, scores.tolist(), strict=True))

    return predict


def build_interface(predictor):
    import gradio as gr

    return gr.Interface(
        fn=predictor,
        inputs=gr.Image(type="pil", label="Test image"),
        outputs=gr.Label(num_top_classes=3, label="Top three model scores"),
        title="PlantVillage leaf classifier",
        description="For visual comparison with labeled examples. Results cannot establish crop health.",
        flagging_mode="never",
        analytics_enabled=False,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    args = parser.parse_args()
    demo = build_interface(load_predictor(args.weights))
    demo.launch(server_name="127.0.0.1", share=False)
