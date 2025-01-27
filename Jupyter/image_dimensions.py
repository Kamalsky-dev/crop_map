def calculate_patches(image_height, image_width, patch_size, stride):
    """
    Calculate number of patches for an image with complete coverage.
    
    Args:
        image_height (int): Height of the image
        image_width (int): Width of the image
        patch_size (int): Size of the square patches
        stride (int): Stride between patches
        
    Returns:
        dict: Dictionary containing patch calculation results
    """
    if patch_size > image_height or patch_size > image_width:
        raise ValueError(f"Patch size ({patch_size}) cannot be larger than image dimensions ({image_height}x{image_width})")
    
    if stride <= 0:
        raise ValueError(f"Stride must be positive, got {stride}")
        
    # Calculate regular grid patches
    regular_rows = list(range(0, image_height - patch_size + 1, stride))
    regular_cols = list(range(0, image_width - patch_size + 1, stride))
    
    # Add edge patches if needed
    if regular_rows[-1] + patch_size < image_height:
        regular_rows.append(image_height - patch_size)
    if regular_cols[-1] + patch_size < image_width:
        regular_cols.append(image_width - patch_size)
    
    # Calculate counts
    total_rows = len(regular_rows)
    total_cols = len(regular_cols)
    total_patches = total_rows * total_cols
    
    # Calculate regular vs edge patches
    regular_row_count = (image_height - patch_size) // stride + 1
    regular_col_count = (image_width - patch_size) // stride + 1
    regular_patches = regular_row_count * regular_col_count
    edge_patches = total_patches - regular_patches
    
    # Generate all patch positions
    positions = []
    for row in regular_rows:
        for col in regular_cols:
            positions.append({
                'start_row': row,
                'end_row': row + patch_size,
                'start_col': col,
                'end_col': col + patch_size
            })
    
    return {
        'image_size': (image_height, image_width),
        'patch_size': patch_size,
        'stride': stride,
        'total_patches': total_patches,
        'regular_patches': regular_patches,
        'edge_patches': edge_patches,
        'grid_shape': (total_rows, total_cols),
        'patch_positions': positions,
        'coverage': {
            'height_coverage': (regular_rows[-1] + patch_size) / image_height * 100,
            'width_coverage': (regular_cols[-1] + patch_size) / image_width * 100
        }
    }

def print_patch_info(patch_data):
    """
    Print formatted patch calculation results.
    
    Args:
        patch_data (dict): Output from calculate_patches function
    """
    print("\nPatch Calculation Results:")
    print(f"Image size: {patch_data['image_size'][0]}x{patch_data['image_size'][1]}")
    print(f"Patch size: {patch_data['patch_size']}")
    print(f"Stride: {patch_data['stride']}")
    print(f"Total patches: {patch_data['total_patches']}")
    print(f"Regular patches: {patch_data['regular_patches']}")
    print(f"Edge patches: {patch_data['edge_patches']}")
    print(f"Grid shape: {patch_data['grid_shape']}")
    print(f"Height coverage: {patch_data['coverage']['height_coverage']:.2f}%")
    print(f"Width coverage: {patch_data['coverage']['width_coverage']:.2f}%")
    
    print("\nPatch Positions:")
    for i, pos in enumerate(patch_data['patch_positions']):
        print(f"\nPatch {i+1}:")
        print(f"Row: {pos['start_row']} to {pos['end_row']}")
        print(f"Col: {pos['start_col']} to {pos['end_col']}")

if __name__ == "__main__":
    import sys
    
    # Get dimensions from command line arguments or use defaults
    try:
        image_height = int(sys.argv[1])
        image_width = int(sys.argv[2])
        patch_size = int(sys.argv[3])
        stride = int(sys.argv[4])
    except IndexError:
        print("Usage: python script.py image_height image_width patch_size stride")
        print("Using default values for demonstration...")
        image_height = int(input("Enter image height: "))
        image_width = int(input("Enter image width: "))
        patch_size = int(input("Enter patch size: "))
        stride = int(input("Enter stride: "))
        
    try:
        result = calculate_patches(image_height, image_width, patch_size, stride)
        print_patch_info(result)
    except ValueError as e:
        print(f"Error: {e}")
        sys.exit(1)