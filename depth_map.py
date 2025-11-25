import torch, cv2, os
from PIL import Image
from torchvision import transforms

def generate_depth(image_path):
    os.makedirs("assets", exist_ok=True)
    model_type = "DPT_Hybrid"

    midas = torch.hub.load("intel-isl/MiDaS", model_type)
    midas.to("cpu").eval()

    transform = torch.hub.load("intel-isl/MiDaS", "transforms").dpt_transform
    img = Image.open(image_path)
    input_batch = transform(img).unsqueeze(0)

    with torch.no_grad():
        prediction = midas(input_batch)
        depth = prediction.squeeze().cpu().numpy()

    depth_normalized = (depth - depth.min()) / (depth.max() - depth.min())
    save_path = "assets/depth_map.png"
    cv2.imwrite(save_path, depth_normalized * 255)
    return save_path
