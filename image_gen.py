from diffusers import StableDiffusionPipeline
import torch, os

def generate_image(prompt):
    os.makedirs("assets", exist_ok=True)

    model_id = "CompVis/stable-diffusion-v1-4"
    pipe = StableDiffusionPipeline.from_pretrained(model_id, torch_dtype=torch.float32)
    pipe.to("cpu")
    
    pipe.safety_checker = lambda images, clip_input: (images, False)
    image = pipe(prompt, height=256, width=256).images[0]
    save_path = "assets/generated_object.png"
    image.save(save_path)
    return save_path
