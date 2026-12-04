s3dis_prompts = {
    # 0: Ceiling (天花板)
    "ceiling": [
        "ceiling",
        "an indoor ceiling",
        "the top surface of a room",
        "overhead covering",
        "plaster ceiling with lights"
    ],
    
    # 1: Floor (地板)
    "floor": [
        "floor",
        "a tiled floor",
        "a carpeted floor",
        "ground surface",
        "walkable area in an office"
    ],
    
    # 2: Wall (墙)
    "wall": [
        "wall",
        "a vertical wall",
        "a painted wall",
        "a concrete wall",
        "an office partition"
    ],
    
    # 3: Beam (梁 - 容易混淆类)
    "beam": [
        "beam",
        "a structural beam",
        "a support beam near the ceiling",
        "a concrete girder",
        "a horizontal structural element",
        "a structural beam",
        "a long narrow structural element",
        "a concrete girder",
        "a load-bearing beam",
    ],
    
    # 4: Column (柱 - 容易混淆类)
    "column": [
        "column",
        "a vertical column",
        "a structural pillar",
        "a concrete support post",
        "a round or square pillar",
        "a freestanding vertical structure",
        "it is not a wall, it is a vertical pillar",
        "a support post in the middle of the room"
    ],
    
    # 5: Window (窗)
    "window": [
        "window",
        "a glass window",
        "an office window",
        "a window frame",
        "transparent glass surface"
    ],
    
    # 6: Door (门)
    "door": [
        "door",
        "a wooden door",
        "an office door",
        "a doorway",
        "door frame and panel"
    ],
    
    # 7: Table (桌子)
    "table": [
        "table",
        "an office desk",
        "a wooden table",
        "a conference table",
        "workstation desk"
    ],
    
    # 8: Chair (椅子)
    "chair": [
        "chair",
        "an office chair",
        "a chair with legs",
        "a seat with a backrest",
        "furniture for sitting"
    ],
    
    # 9: Sofa (沙发)
    "sofa": [
        "sofa",
        "a couch",
        "a lounge sofa",
        "padded seating",
        "furniture in the lounge"
    ],
    
    # 10: Bookcase (书柜)
    "bookcase": [
        "bookcase",
        "a bookshelf",
        "a storage cabinet",
        "shelves filled with items",
        "furniture for storing books"
    ],
    
    # 11: Board (板 - 白板/黑板)
    "board": [
        "board",
        "a whiteboard",
        "a blackboard",
        "writing board on the wall",
        "presentation board"
    ],
    
    
    # CLIP 很难理解 "Clutter"，必须列举常见杂物
    "clutter": [
        "clutter",
        "miscellaneous items",
        "scattered objects",
        "office equipment and trash",
        "computer, monitor, or bag",
        "small objects on the table"
    ]
}

Base_templates = [
    "a point cloud of a {}.",
    "a 3D scan of a {}.",
    "a voxelized 3D model of a {}.",
    "a 3D point cloud representation of a {}.",
    "a detailed 3D scan of a {}.",
    "a 3D reconstruction of a {}.",
    "a LiDAR scan of a {}.",
    "a depth map of a {}.",
    "a 3D model of a {}.",
    "a rendering of a {}.",
    "a 3D shape of a {}.",
    "an indoor scene containing a {}.",
    "a room with a {}.",
    "a {} in an indoor environment.",
    "a {} in a scene.",
    "there is a {} in the scene.",
    "a cropped rendering of a {}.",
    "a bright photo of a {}.",
    "a dark photo of a {}.",
    "a blurry photo of a {}.",
    "a 3D representation of a {}.",
    "a 3D indoor object: {}.",
    "a 3D rendering of a {}.",
]

import torch
import clip

def generate_s3dis_text_embeddings(
    model,
    s3dis_prompts,
    base_templates
):
    """
    Each S3DIS class prototype =
    mean( base template prompts + class-specific prompts )
    """

    s3dis_classes = [
        "ceiling", "floor", "wall", "beam", "column", "window", "door",
        "table", "chair", "sofa", "bookcase", "board", "clutter"
    ]

    device = next(model.parameters()).device
    text_features = []

    with torch.no_grad():
        for class_name in s3dis_classes:

            assert class_name in s3dis_prompts, \
                f"Missing prompts for class: {class_name}"

           
            base_prompts = [
                tmpl.format(class_name)
                for tmpl in base_templates
            ]

            
            class_specific_prompts = s3dis_prompts[class_name]

            
            all_prompts = base_prompts + class_specific_prompts
            #print(all_prompts)
           
            text_tokens = clip.tokenize(all_prompts).to(device)
            text_embeds = model.encode_text(text_tokens)

            
            text_embeds = text_embeds / text_embeds.norm(
                dim=-1, keepdim=True
            )

           
            class_embed = text_embeds.mean(dim=0)

           
            class_embed = class_embed / class_embed.norm()

            text_features.append(class_embed)

    
    return torch.stack(text_features, dim=0)


model, preprocess = clip.load("ViT-B/16", device="cuda")

text_embed_matrix = generate_s3dis_text_embeddings(
    model,
    s3dis_prompts,     
    Base_templates
)

import os
import torch.nn as nn
import torch.nn.functional as F



class TextProjection(nn.Module):
    def __init__(self, in_dim=512, hidden_dim=256, out_dim=64):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden_dim, bias=False)
        self.norm1 = nn.LayerNorm(hidden_dim)

        self.fc2 = nn.Linear(hidden_dim, out_dim, bias=False)
        self.norm2 = nn.LayerNorm(out_dim)

    def forward(self, x):
        z256 = self.norm1(self.fc1(x))
        z256 = F.gelu(z256)

        z64 = self.norm2(self.fc2(z256))
        z64 = F.normalize(z64, dim=-1)       
        return z64

proj = TextProjection(
    in_dim=text_embed_matrix.shape[1],
    hidden_dim=256,
    out_dim=64
).to(text_embed_matrix)

anchor_feature_64 = proj(text_embed_matrix)

print("Original CLIP text embed shape:", text_embed_matrix.shape)
print("Projected anchor feature shape:", anchor_feature_64.shape)




base_dir = "/gemini/code/Pointcept/clip_feature/" 
clip_anchor_path = os.path.join(base_dir, "s3dis_clip_text64_embeddings.pt")

torch.save(anchor_feature_64.cpu(),clip_anchor_path)

print(f"Saved to {clip_anchor_path}")
print(f"Shape: {anchor_feature_64.shape}")


