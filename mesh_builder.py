import open3d as o3d
import numpy as np
import cv2, os

def depth_to_mesh(depth_file):
    os.makedirs("assets", exist_ok=True)
    depth = cv2.imread(depth_file, cv2.IMREAD_UNCHANGED)
    h, w = depth.shape[:2]
    fx = fy = 500.0
    cx, cy = w / 2, h / 2

    img = o3d.geometry.Image(depth.astype(np.float32))
    intrinsic = o3d.camera.PinholeCameraIntrinsic(w, h, fx, fy, cx, cy)
    pcd = o3d.geometry.PointCloud.create_from_depth_image(img, intrinsic)
    mesh, _ = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(pcd, depth=8)
    mesh.compute_vertex_normals()

    save_path = "assets/output_3d.obj"
    o3d.io.write_triangle_mesh(save_path, mesh)
    return save_path
