import torch
import os


base_dir = "/gemini/code/Pointcept/clip_feature/" 
s3dis_path = os.path.join(base_dir, "s3dis_class_weights.pkl")
os.makedirs(os.path.dirname(s3dis_path), exist_ok=True)
def generate_weights(save_path=s3dis_path):
    # S3DIS 13 类定义
    class_names = [
        'ceiling', 'floor', 'wall', 'beam', 'column', 'window', 'door',
        'table', 'chair', 'sofa', 'bookcase', 'board', 'clutter'
    ]
       
    weights = torch.tensor([1.0] * len(class_names), dtype=torch.float32)

    
    weights[3] = 3.0  
    weights[4] = 2.0
    
  

    print(f"Generating Class Weights for {len(class_names)} classes...")
    print("-" * 30)
    for i, name in enumerate(class_names):
        print(f"Class {i:2d} ({name:8s}): Weight = {weights[i].item():.1f}")
    print("-" * 30)
    
   
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    torch.save(weights, save_path)
    print(f"✅ Weights saved to: {save_path}")

if __name__ == "__main__":
    generate_weights()