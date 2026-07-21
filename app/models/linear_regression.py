import torch
from torch import nn

import os

class LinearRegressionModel(nn.Module):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.reg_head = nn.Linear(1,1)
        
    def forward(self, inputs):
        return self.reg_head(inputs)
    

def load_model(weight_path:str):
    """
    Hàm load trọng số mô hình
    """
    model = LinearRegressionModel()
    try:
        model.load_state_dict(
        torch.load(weight_path, map_location="cpu", weights_only= True)
        )
    except Exception as e:
        print(f"\n[LỖI] Không thể load mô hình tại đường dẫn: {weight_path}")
        print(f"Chi tiết lỗi hệ thống: {e}")
        print(f"File xảy ra lỗi: {os.path.basename(__file__)}")
        
        raise e

    model.eval()
    return model
 
