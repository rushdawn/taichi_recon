
import crip.io as cio
import taichi as ti
import numpy as np
import math
import matplotlib.pyplot as plt
import cv2


ti.init(arch=ti.gpu, default_fp=ti.f32)

import taichi as ti
import numpy as np
import math
import matplotlib.pyplot as plt
import cv2

ti.init(arch=ti.gpu, default_fp=ti.f32)

@ti.data_oriented
class RingArtifactFilter2D:
    def __init__(self, height, width, polar_height=512, polar_width=512):
        self.height = height
        self.width = width
        self.polar_height = polar_height
        self.polar_width = polar_width
        
        # 原始图像和结果
        self.image = ti.field(dtype=ti.f32, shape=(height, width))
        self.filtered_image = ti.field(dtype=ti.f32, shape=(height, width))
        
        # 极坐标系图像
        self.polar_image = ti.field(dtype=ti.f32, shape=(polar_height, polar_width))
        self.polar_radial_filtered = ti.field(dtype=ti.f32, shape=(polar_height, polar_width))
        self.polar_final = ti.field(dtype=ti.f32, shape=(polar_height, polar_width))
        
        # 环形伪影
        self.ring_artifacts = ti.field(dtype=ti.f32, shape=(height, width))
        
        # 图像中心坐标
        self.center_x = width // 2
        self.center_y = height // 2
        self.max_radius = min(self.center_x, self.center_y) * 0.9
    
    def load_image(self, image_data):
        """加载2D图像数据"""
        if isinstance(image_data, np.ndarray):
            if len(image_data.shape) == 3:  # 如果是3D数据，取中间切片
                mid_slice = image_data.shape[0] // 2
                image_data = image_data[mid_slice]
            self.image.from_numpy(image_data.astype(np.float32))
        else:
            raise ValueError("Input must be numpy array")
    
    def get_result(self):
        """获取处理结果"""
        return self.filtered_image.to_numpy()
    
    def get_ring_artifacts(self):
        """获取提取的环形伪影"""
        return self.ring_artifacts.to_numpy()
    
    def get_polar_image(self):
        """获取极坐标图像"""
        return self.polar_image.to_numpy()
    
    def get_polar_radial_filtered(self):
        """获取径向滤波后的极坐标图像"""
        return self.polar_radial_filtered.to_numpy()
    
    def get_polar_final(self):
        """获取最终极坐标图像"""
        return self.polar_final.to_numpy()
    
    @ti.kernel
    def cartesian_to_polar(self):
        """将笛卡尔坐标系转换为极坐标系"""
        for r, theta in ti.ndrange(self.polar_height, self.polar_width):
            # 计算极坐标对应的笛卡尔坐标
            radius = r * self.max_radius / self.polar_height
            angle = 2 * math.pi * theta / self.polar_width
            
            x = self.center_x + radius * ti.cos(angle)
            y = self.center_y + radius * ti.sin(angle)
            
            # 整数转换
            x0 = ti.cast(ti.floor(x), ti.i32)
            y0 = ti.cast(ti.floor(y), ti.i32)
            x1 = x0 + 1
            y1 = y0 + 1
            
            # 边界检查
            x0 = ti.max(0, ti.min(x0, self.width - 1))
            x1 = ti.max(0, ti.min(x1, self.width - 1))
            y0 = ti.max(0, ti.min(y0, self.height - 1))
            y1 = ti.max(0, ti.min(y1, self.height - 1))
            
            # 插值权重
            wx = x - x0
            wy = y - y0
            
            # 双线性插值
            value = (1 - wx) * (1 - wy) * self.image[y0, x0] + \
                    wx * (1 - wy) * self.image[y0, x1] + \
                    (1 - wx) * wy * self.image[y1, x0] + \
                    wx * wy * self.image[y1, x1]
            
            self.polar_image[r, theta] = value
    
    @ti.kernel
    def apply_radial_filter(self):
        """径向滤波 - 提取环形伪影和噪声"""
        for theta in range(self.polar_width):
            window_size = 21
            half_window = window_size // 2
            
            for r in range(self.polar_height):
                sum_val = 0.0
                count = 0
                
                for dr in range(-half_window, half_window + 1):
                    r_idx = r + dr
                    if 0 <= r_idx < self.polar_height:
                        sum_val += self.polar_image[r_idx, theta]
                        count += 1
                
                if count > 0:
                    avg = sum_val / count
                    self.polar_radial_filtered[r, theta] = self.polar_image[r, theta] - avg
                else:
                    self.polar_radial_filtered[r, theta] = 0.0
    
    @ti.kernel
    def apply_angular_filter(self):
        """角度方向滤波 - 提取真正的环形伪影"""
        for r in range(self.polar_height):
            window_size = 31
            half_window = window_size // 2
            
            for theta in range(self.polar_width):
                sum_val = 0.0
                count = 0
                
                for dtheta in range(-half_window, half_window + 1):
                    theta_idx = (theta + dtheta) % self.polar_width
                    sum_val += self.polar_radial_filtered[r, theta_idx]
                    count += 1
                
                if count > 0:
                    self.polar_final[r, theta] = sum_val / count
                else:
                    self.polar_final[r, theta] = 0.0
    
    @ti.kernel
    def polar_to_cartesian(self, polar_field: ti.template(), output_field: ti.template()):
        """将极坐标系转换回笛卡尔坐标系"""
        for i, j in ti.ndrange(self.height, self.width):
            dx = j - self.center_x
            dy = i - self.center_y
            
            radius = ti.sqrt(dx*dx + dy*dy)
            angle = ti.atan2(dy, dx)
            if angle < 0:
                angle += 2 * math.pi
            
            r_idx = radius * self.polar_height / self.max_radius
            theta_idx = angle * self.polar_width / (2 * math.pi)
            
            r_idx = ti.max(0, ti.min(r_idx, self.polar_height - 1))
            theta_idx = ti.max(0, ti.min(theta_idx, self.polar_width - 1))
            
            r0 = ti.cast(ti.floor(r_idx), ti.i32)
            t0 = ti.cast(ti.floor(theta_idx), ti.i32)
            r1 = r0 + 1
            t1 = t0 + 1
            
            r0 = ti.max(0, ti.min(r0, self.polar_height - 1))
            r1 = ti.max(0, ti.min(r1, self.polar_height - 1))
            t0 = ti.max(0, ti.min(t0, self.polar_width - 1))
            t1 = ti.max(0, ti.min(t1, self.polar_width - 1))
            
            wr = r_idx - r0
            wt = theta_idx - t0
            
            value = (1 - wr) * (1 - wt) * polar_field[r0, t0] + \
                    wr * (1 - wt) * polar_field[r0, t1] + \
                    (1 - wr) * wt * polar_field[r1, t0] + \
                    wr * wt * polar_field[r1, t1]
            
            output_field[i, j] = value

    @ti.kernel
    def subtract_ring_artifacts(self):
        """从原始图像中减去环形伪影"""
        for i, j in ti.ndrange(self.height, self.width):
            self.filtered_image[i, j] = self.image[i, j] - self.ring_artifacts[i, j]
    
    def process(self):
        """处理图像并返回所有中间结果"""
        print("Converting to polar coordinates...")
        self.cartesian_to_polar()
        
        print("Applying radial filter...")
        self.apply_radial_filter()
        
        print("Applying angular filter...")
        self.apply_angular_filter()
        
        print("Converting ring artifacts back to cartesian...")
        self.polar_to_cartesian(self.polar_final, self.ring_artifacts)
        
        print("Subtracting ring artifacts from original image...")
        self.subtract_ring_artifacts()  # 使用kernel函数进行减法
        
        print("Processing completed!")
    
    def visualize_results(self, save_path=None):
        """可视化所有处理步骤的结果"""
        # 获取所有中间结果
        original = self.image.to_numpy()
        polar_img = self.polar_image.to_numpy()
        polar_radial = self.polar_radial_filtered.to_numpy()
        polar_final = self.polar_final.to_numpy()
        rings = self.ring_artifacts.to_numpy()
        filtered = self.filtered_image.to_numpy()
        
        # 创建可视化图像
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        fig.suptitle('Ring Artifact Filtering Process', fontsize=16)
        
        # 原始图像
        im0 = axes[0, 0].imshow(original, cmap='gray')
        axes[0, 0].set_title('Original Image')
        axes[0, 0].axis('off')
        plt.colorbar(im0, ax=axes[0, 0], fraction=0.046)
        
        # 极坐标图像
        im1 = axes[0, 1].imshow(polar_img, cmap='gray', aspect='auto')
        axes[0, 1].set_title('Polar Coordinates')
        axes[0, 1].set_xlabel('Angle')
        axes[0, 1].set_ylabel('Radius')
        plt.colorbar(im1, ax=axes[0, 1], fraction=0.046)
        
        # 径向滤波后的极坐标图像
        im2 = axes[0, 2].imshow(polar_radial, cmap='gray', aspect='auto')
        axes[0, 2].set_title('After Radial Filtering')
        axes[0, 2].set_xlabel('Angle')
        axes[0, 2].set_ylabel('Radius')
        plt.colorbar(im2, ax=axes[0, 2], fraction=0.046)
        
        # 角度滤波后的极坐标图像
        im3 = axes[1, 0].imshow(polar_final, cmap='gray', aspect='auto')
        axes[1, 0].set_title('After Angular Filtering')
        axes[1, 0].set_xlabel('Angle')
        axes[1, 0].set_ylabel('Radius')
        plt.colorbar(im3, ax=axes[1, 0], fraction=0.046)
        
        # 提取的环形伪影
        im4 = axes[1, 1].imshow(rings, cmap='gray')
        axes[1, 1].set_title('Extracted Ring Artifacts')
        axes[1, 1].axis('off')
        plt.colorbar(im4, ax=axes[1, 1], fraction=0.046)
        
        # 最终结果
        im5 = axes[1, 2].imshow(filtered, cmap='gray')
        axes[1, 2].set_title('Filtered Result')
        axes[1, 2].axis('off')
        plt.colorbar(im5, ax=axes[1, 2], fraction=0.046)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Results saved to {save_path}")
        
        plt.show()
        
        return fig

    def visualize_comparison(self, save_path=None):
        """对比原始图像和处理结果的差异"""
        original = self.image.to_numpy()
        filtered = self.filtered_image.to_numpy()
        rings = self.ring_artifacts.to_numpy()
        
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        
        # 原始图像
        im0 = axes[0, 0].imshow(original, cmap='gray')
        axes[0, 0].set_title('Original Image')
        axes[0, 0].axis('off')
        plt.colorbar(im0, ax=axes[0, 0])
        
        # 处理后的图像
        im1 = axes[0, 1].imshow(filtered, cmap='gray')
        axes[0, 1].set_title('Filtered Image')
        axes[0, 1].axis('off')
        plt.colorbar(im1, ax=axes[0, 1])
        
        # 差异图像
        diff = original - filtered
        im2 = axes[1, 0].imshow(diff, cmap='RdBu_r', vmin=-np.max(np.abs(diff)), vmax=np.max(np.abs(diff)))
        axes[1, 0].set_title('Difference (Original - Filtered)')
        axes[1, 0].axis('off')
        plt.colorbar(im2, ax=axes[1, 0])
        
        # 提取的环形伪影
        im3 = axes[1, 1].imshow(rings, cmap='hot')
        axes[1, 1].set_title('Extracted Ring Artifacts')
        axes[1, 1].axis('off')
        plt.colorbar(im3, ax=axes[1, 1])
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()

# 使用示例
def create_test_image_with_rings(size=512):
    """创建带有环形伪影的测试图像"""
    image = np.zeros((size, size), dtype=np.float32)
    
    # 创建一些圆形结构
    center = size // 2
    for r in range(10, size//2, 30):
        cv2.circle(image, (center, center), r, 1.0, 2)
    
    # 添加环形伪影（特定半径的强环）
    for ring_radius in [80, 160, 240, 320]:
        for theta in np.linspace(0, 2*np.pi, 100):
            x = int(center + ring_radius * np.cos(theta))
            y = int(center + ring_radius * np.sin(theta))
            if 0 <= x < size and 0 <= y < size:
                image[y, x] += 0.5  # 添加环形伪影
    
    # 添加一些噪声
    image += np.random.normal(0, 0.1, image.shape)
    
    return image

if __name__ == "__main__":
    # 创建测试图像
    test_image = cio.imreadTiff(r'D:/Code/newrec.tif')[80,:,:]
    
    # 创建滤波器实例
    filter = RingArtifactFilter2D(512, 512, polar_height=400, polar_width=512)
    
    # 加载图像
    filter.load_image(test_image)
    
    # 处理图像
    filter.process()
    
    # 可视化详细结果
    filter.visualize_results("ring_artifact_filtering_results.png")
    
    # 可视化对比结果
    filter.visualize_comparison("ring_artifact_comparison.png")
    
    # 显示统计信息
    original = filter.image.to_numpy()
    filtered = filter.get_result()
    rings = filter.get_ring_artifacts()
    
    print(f"Original image range: [{original.min():.3f}, {original.max():.3f}]")
    print(f"Filtered image range: [{filtered.min():.3f}, {filtered.max():.3f}]")
    print(f"Ring artifacts range: [{rings.min():.3f}, {rings.max():.3f}]")
    print(f"Ring artifacts energy: {np.sum(rings**2):.3f}")
