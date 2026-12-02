from algorithm import compare_images

if __name__ == "__main__":
    compare_images("original.webp", "modified.webp",
                 output_path="diff.png",
                 pixel_threshold=25,
                 min_pixels=80,
                 debug_mask_path="mask.png")  
