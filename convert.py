import numpy as np
import matplotlib.pyplot as plt
from moviepy.editor import ImageSequenceClip
import os
from tqdm import tqdm


def create_video_from_npy(npy_path, output_path, fps=20):
    """
    使用从 plot_3d_global.py 中提取的精确骨架信息，
    将NPY文件转换为骨架动画视频。
    """
    print(f"正在加载NPY文件: {npy_path}")
    motion_data = np.load(npy_path)

    if motion_data.shape[1] != 22 or motion_data.shape[2] != 3:
        raise ValueError("NPY文件的数据形状不是 (帧数, 22, 3)")

    kinetic_chain = [
        [0, 2, 5, 8, 11],
        [0, 1, 4, 7, 10],
        [0, 3, 6, 9, 12, 15],
        [9, 14, 17, 19, 21],
        [9, 13, 16, 18, 20]
    ]
    chain_colors = ['red', 'blue', 'black', 'red', 'blue']

    frames = []

    min_vals = motion_data.min(axis=(0, 1))
    max_vals = motion_data.max(axis=(0, 1))
    max_range = (max_vals - min_vals).max()
    center = (max_vals + min_vals) / 2

    plot_min = center - max_range / 2 - 0.1 * max_range
    plot_max = center + max_range / 2 + 0.1 * max_range

    for frame_joints in tqdm(motion_data, desc="正在生成帧"):
        fig, ax = plt.subplots(figsize=(8, 8))

        floor_y = min_vals[1] - 0.1
        ax.fill_between([plot_min[0], plot_max[0]], floor_y - 0.2, floor_y, color='lightgray', alpha=0.7)

        for i, chain in enumerate(kinetic_chain):
            chain_joints = frame_joints[chain]
            ax.plot(chain_joints[:, 0], chain_joints[:, 1], color=chain_colors[i], linewidth=3)

        ax.set_xlim(plot_min[0], plot_max[0])
        ax.set_ylim(plot_min[1], plot_max[1])
        ax.set_aspect('equal', adjustable='box')
        ax.axis('off')

        fig.canvas.draw()
        frame_image = np.frombuffer(fig.canvas.tostring_rgb(), dtype='uint8')
        frame_image = frame_image.reshape(fig.canvas.get_width_height()[::-1] + (3,))
        frames.append(frame_image)
        plt.close(fig)

    print("\n正在将帧合成为视频...")
    clip = ImageSequenceClip(frames, fps=fps)

    if output_path.endswith('.gif'):
        clip.write_gif(output_path)
    else:
        # --- THIS IS THE CORRECTED LINE ---
        clip.write_videofile(output_path, codec='libx264')

    print(f"成功！视频已保存到: {output_path}")


if __name__ == '__main__':
    input_npy = 'output/visualize_test_path.npy'
    output_video = 'visualize_test_video.mp4'

    if not os.path.exists(input_npy):
        print(f"错误：输入文件 '{input_npy}' 未找到。")
    else:
        create_video_from_npy(input_npy, output_video, fps=20)