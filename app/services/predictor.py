from app.models.linear_regression import load_model
import torch

MODEL = load_model(weight_path= "checkpoints/pytorch_ex7.pth")

def predict(inputs):
    
    x = torch.tensor([[inputs]], dtype= torch.float32)


    with torch.no_grad():
        score = MODEL(x).item()

    return {
        "score": score
    }
