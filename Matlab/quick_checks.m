% Read the downloaded Sentinel-1 GeoTIFF
filename = "E:\crop_map\Data\Sentinel-1\2022\S1_SAR_2022-01-28_filtered.tif";
[A, R] = readgeoraster(filename);

% Extract VV and VH bands
VV = A(:,:,1);  % First band is VV
VH = A(:,:,2);  % Second band is VH

% Convert to double if not already
VV = double(VV);
VH = double(VH);

% Create a figure with subplots
figure('Position', [100 100 1800 800]);

% Plot VV band
subplot(1,2,1);
imagesc(VV, [-25 0]);  % Typical range for VV
colormap('gray');
colorbar;
title('VV Polarization (dB)');
axis equal tight;

% Plot VH band
subplot(1,2,2);
imagesc(VH, [-35 -10]);  % Typical range for VH
colormap('gray');
colorbar;
title('VH Polarization (dB)');
axis equal tight;

% You can also calculate and visualize the VH/VV ratio
VHVVratio = VH - VV;  % In dB, subtraction is equivalent to ratio
figure;
imagesc(VHVVratio, [-15 0]);
colormap('gray');
colorbar;
title('VH/VV Ratio (dB)');
axis equal tight;

%% 
% Read the georeferenced NDVI images
[ndvi1, R1] = readgeoraster("E:\crop_map\Data\Sentinel-2\2022\sentinel2_2022-07-22.tif"); % 801x451
[ndvi2, R2] = readgeoraster("E:\crop_map\Data\NDVI\S2A_MSIL2A_20220722_ndvi_SNAP.tif"); % 816x450
[ndvi3, R3] = readgeoraster("E:\crop_map\Data\NDVI\S2A_MSIL2A_20220722_all_bands.tif"); % 816x450
factor = 0.0001;
offset = -0.1;
ndvi1 = double(ndvi1); 
ndvi2 = double(ndvi2);
ndvi3 = double(ndvi3);
NIR=ndvi3(:,:,8)*factor + offset;
RED=ndvi3(:,:,4)*factor + offset;
ndvi2 = ndvi2(:,:,1);
ndvi3 = (NIR - RED)./(NIR + RED);
ndvi1 = (ndvi1(:,:,4) - ndvi1(:,:,3))./(ndvi1(:,:,4) + ndvi1(:,:,3));
%ndvi1 = ndvi1(:,:,13);
% Print image sizes for verification
fprintf('Size of Image 1: %d x %d\n', size(ndvi1));
fprintf('Size of Image 2: %d x %d\n', size(ndvi2));
fprintf('Size of Image 3: %d x %d\n', size(ndvi3));

% Define the desired output size
desired_height = 790;
desired_width = 440;

% Function to crop image using UTM coordinates
function [cropped_img] = cropWithUTM(img, R, poly, desired_height, desired_width)
    % Convert UTM coordinates back to pixel coordinates for this image
    [cols, rows] = worldToIntrinsic(R, poly.Vertices(:,1), poly.Vertices(:,2));
    
    % Round to nearest pixel
    cols = round(cols);
    rows = round(rows);
    
    % Get bounding box
    min_row = max(1, min(rows));
    max_row = min(size(img,1), max(rows));
    min_col = max(1, min(cols));
    max_col = min(size(img,2), max(cols));
    
    % Ensure we don't exceed image boundaries
    if min_row < 1 || max_row > size(img,1) || min_col < 1 || max_col > size(img,2)
        error('Crop region exceeds image boundaries');
    end
    
    % Crop the image
    cropped_img = img(min_row:max_row, min_col:max_col);
    
    % Resize to exactly match desired dimensions while preserving aspect ratio
    cropped_img = imresize(cropped_img, [desired_height, desired_width], 'bilinear');
end

% Calculate safe starting points for the first image
percent_margin = 0.05; % 5% margin from edges
start_row = round(size(ndvi1,1) * percent_margin);
start_col = round(size(ndvi1,2) * percent_margin);
end_row = start_row + round(size(ndvi1,1) * 0.8);
end_col = start_col + round(size(ndvi1,2) * 0.8);

% Create pixel coordinates for the rectangle corners
pixel_coords = [
    start_col, start_row;
    end_col, start_row;
    end_col, end_row;
    start_col, end_row;
    start_col, start_row
];

% Convert pixel coordinates to world coordinates (UTM)
[x, y] = intrinsicToWorld(R1, pixel_coords(:,1), pixel_coords(:,2));
utm_coords = [x, y];

% Create a polygon from UTM coordinates
poly = polyshape(x, y);

try
    % Crop all three images using the UTM polygon
    ndvi1_cropped = cropWithUTM(ndvi1, R1, poly, desired_height, desired_width);
    ndvi2_cropped = cropWithUTM(ndvi2, R2, poly, desired_height, desired_width);
    ndvi3_cropped = cropWithUTM(ndvi3, R3, poly, desired_height, desired_width);
    
    % Create figure with proper size ratio
    figure('Position', [100 100 2400 800]);
    
    % Plot first cropped NDVI image
    subplot(1,4,1)
    im1 = imagesc(ndvi1_cropped);
    colormap('jet');
    c1 = colorbar;
    title('NDVI calculated based on exported bands from GEE');
    ylabel(c1, 'NDVI');
    pbaspect([desired_width desired_height 1]);
    
    % Plot second cropped NDVI image
    subplot(1,4,2)
    im2 = imagesc(ndvi2_cropped);
    colormap('jet');
    c2 = colorbar;
    title('NDVI calculated in SNAP');
    ylabel(c2, 'NDVI');
    pbaspect([desired_width desired_height 1]);
    
    % Plot third cropped NDVI image
    subplot(1,4,3)
    im3 = imagesc(ndvi3_cropped);
    colormap('jet');
    c3 = colorbar;
    title('NDVI calculated based on exported bands from SNAP');
    ylabel(c3, 'NDVI');
    pbaspect([desired_width desired_height 1]);
    
    % Ensure same color scaling for all images
    clim_min = min([min(ndvi1_cropped(:)), min(ndvi2_cropped(:)), min(ndvi3_cropped(:))]);
    clim_max = max([max(ndvi1_cropped(:)), max(ndvi2_cropped(:)), max(ndvi3_cropped(:))]);
    caxis([clim_min, clim_max]);
    
    % Calculate and plot average difference image
    diff_image = (abs(ndvi2_cropped - ndvi1_cropped) + abs(ndvi3_cropped - ndvi1_cropped) + abs(ndvi3_cropped - ndvi2_cropped)) / 3;
    
    subplot(1,4,4)
    im4 = imagesc(diff_image);
    colormap('jet');
    c4 = colorbar;
    title('Average Difference Image');
    ylabel(c4, 'Average NDVI Difference');
    pbaspect([desired_width desired_height 1]);
    
    % Make all axes the same size
    ax1 = gca;
    set([ax1], 'PlotBoxAspectRatio', [desired_width desired_height 1]);
    
    % Calculate comparison metrics for all pairs
    fprintf('\nComparison Metrics:\n');
    
    % NDVI1 vs NDVI2
    correlation12 = corr2(ndvi1_cropped, ndvi2_cropped);
    mae12 = mean(abs(ndvi2_cropped(:) - ndvi1_cropped(:)));
    rmse12 = sqrt(mean((ndvi2_cropped(:) - ndvi1_cropped(:)).^2));
    ssim12 = ssim(ndvi1_cropped, ndvi2_cropped);
    
    % NDVI1 vs NDVI3
    correlation13 = corr2(ndvi1_cropped, ndvi3_cropped);
    mae13 = mean(abs(ndvi3_cropped(:) - ndvi1_cropped(:)));
    rmse13 = sqrt(mean((ndvi3_cropped(:) - ndvi1_cropped(:)).^2));
    ssim13 = ssim(ndvi1_cropped, ndvi3_cropped);
    
    % NDVI2 vs NDVI3
    correlation23 = corr2(ndvi2_cropped, ndvi3_cropped);
    mae23 = mean(abs(ndvi3_cropped(:) - ndvi2_cropped(:)));
    rmse23 = sqrt(mean((ndvi3_cropped(:) - ndvi2_cropped(:)).^2));
    ssim23 = ssim(ndvi2_cropped, ndvi3_cropped);
    
    % Display statistics
    fprintf('\nNDVI1 vs NDVI2:\n');
    fprintf('Correlation: %.4f, MAE: %.4f, RMSE: %.4f, SSIM: %.4f\n', correlation12, mae12, rmse12, ssim12);
    fprintf('\nNDVI1 vs NDVI3:\n');
    fprintf('Correlation: %.4f, MAE: %.4f, RMSE: %.4f, SSIM: %.4f\n', correlation13, mae13, rmse13, ssim13);
    fprintf('\nNDVI2 vs NDVI3:\n');
    fprintf('Correlation: %.4f, MAE: %.4f, RMSE: %.4f, SSIM: %.4f\n', correlation23, mae23, rmse23, ssim23);
    
    % Create histogram subplots in a new figure
    figure('Position', [100 100 1200 400]);
    
    % Histogram for NDVI1
    subplot(1,3,1)
    histogram(ndvi1_cropped(:), 512, 'Normalization', 'probability');
    title('NDVI calculated based on exported bands from GEE');
    xlabel('NDVI values');
    ylabel('Relative Frequency');
    grid on;
    
    % Histogram for NDVI2
    subplot(1,3,2)
    histogram(ndvi2_cropped(:), 512, 'Normalization', 'probability');
    title('NDVI calculated in SNAP');
    xlabel('NDVI values');
    ylabel('Relative Frequency');
    grid on;
    
    % Histogram for NDVI3
    subplot(1,3,3)
    histogram(ndvi3_cropped(:), 512, 'Normalization', 'probability');
    title('NDVI calculated based on exported bands from SNAP');
    xlabel('NDVI values');
    ylabel('Relative Frequency');
    grid on;
    
catch err
    fprintf('Error occurred: %s\n', err.message);
    fprintf('Please adjust the cropping parameters if needed.\n');
end
%% 

[ndvi1, R1] = readgeoraster("E:\crop_map\Data\Sentinel-2\2022\sentinel2_2022-07-22.tif"); % 801x451
[ndvi2, R2] = readgeoraster("E:\crop_map\Data\NDVI\S2A_MSIL2A_20220722_ndvi_SNAP.tif"); % 816x450
[ndvi3, R3] = readgeoraster("E:\crop_map\Data\NDVI\S2A_MSIL2A_20220722_all_bands.tif"); % 816x450
% Read the georeferenced images
[img1, R1] = readgeoraster("E:\crop_map\Data\Sentinel-2\2022\sentinel2_2022-07-22.tif"); % 801x451
[img2, R2] = readgeoraster("E:\crop_map\Data\NDVI\S2A_MSIL2A_20220722_all_bands.tif"); % 816x450

% Convert to single precision
img1 = single(img1);
img2 = single(img2);

% Extract NIR and RED bands (adjust band numbers if needed)
factor = 0.0001;
offset = -0.1;

% Image 1 bands
NIR1 = img1(:,:,8)*factor + offset;
RED1 = img1(:,:,4)*factor + offset;

% Image 2 bands
NIR2 = img2(:,:,8)*factor + offset;
RED2 = img2(:,:,4)*factor + offset;

% Print image sizes for verification
fprintf('Size of Image 1: %d x %d\n', size(img1));
fprintf('Size of Image 2: %d x %d\n', size(img2));

% Define the desired output size
desired_height = 790;
desired_width = 440;

% Function to crop image using UTM coordinates
function [cropped_img] = cropWithUTM(img, R, poly, desired_height, desired_width)
    % Convert UTM coordinates back to pixel coordinates for this image
    [cols, rows] = worldToIntrinsic(R, poly.Vertices(:,1), poly.Vertices(:,2));
    
    % Round to nearest pixel
    cols = round(cols);
    rows = round(rows);
    
    % Get bounding box
    min_row = max(1, min(rows));
    max_row = min(size(img,1), max(rows));
    min_col = max(1, min(cols));
    max_col = min(size(img,2), max(cols));
    
    % Ensure we don't exceed image boundaries
    if min_row < 1 || max_row > size(img,1) || min_col < 1 || max_col > size(img,2)
        error('Crop region exceeds image boundaries');
    end
    
    % Crop the image
    cropped_img = img(min_row:max_row, min_col:max_col);
    
    % Resize to exactly match desired dimensions while preserving aspect ratio
    cropped_img = imresize(cropped_img, [desired_height, desired_width], 'bilinear');
end

% Calculate safe starting points for the first image
percent_margin = 0.05; % 5% margin from edges
start_row = round(size(img1,1) * percent_margin);
start_col = round(size(img1,2) * percent_margin);
end_row = start_row + round(size(img1,1) * 0.8);
end_col = start_col + round(size(img1,2) * 0.8);

% Create pixel coordinates for the rectangle corners
pixel_coords = [
    start_col, start_row;
    end_col, start_row;
    end_col, end_row;
    start_col, end_row;
    start_col, start_row
];

% Convert pixel coordinates to world coordinates (UTM)
[x, y] = intrinsicToWorld(R1, pixel_coords(:,1), pixel_coords(:,2));
utm_coords = [x, y];

% Create a polygon from UTM coordinates
poly = polyshape(x, y);

try
    % Crop all bands using the UTM polygon
    NIR1_cropped = cropWithUTM(NIR1, R1, poly, desired_height, desired_width);
    RED1_cropped = cropWithUTM(RED1, R1, poly, desired_height, desired_width);
    NIR2_cropped = cropWithUTM(NIR2, R2, poly, desired_height, desired_width);
    RED2_cropped = cropWithUTM(RED2, R2, poly, desired_height, desired_width);
    
    % Create figure for band comparison
    figure('Position', [100 100 1200 500]);
    
    % Plot NIR bands
    subplot(2,2,1)
    imagesc(NIR1_cropped);
    colormap('jet');
    colorbar;
    title('NIR Band - Image 1');
    pbaspect([desired_width desired_height 1]);
    
    subplot(2,2,2)
    imagesc(NIR2_cropped);
    colormap('jet');
    colorbar;
    title('NIR Band - Image 2');
    pbaspect([desired_width desired_height 1]);
    
    % Plot RED bands
    subplot(2,2,3)
    imagesc(RED1_cropped);
    colormap('jet');
    colorbar;
    title('RED Band - Image 1');
    pbaspect([desired_width desired_height 1]);
    
    subplot(2,2,4)
    imagesc(RED2_cropped);
    colormap('jet');
    colorbar;
    title('RED Band - Image 2');
    pbaspect([desired_width desired_height 1]);
    
    % Calculate statistics for NIR bands
    correlation_nir = corr2(NIR1_cropped, NIR2_cropped);
    mae_nir = mean(abs(NIR2_cropped(:) - NIR1_cropped(:)));
    rmse_nir = sqrt(mean((NIR2_cropped(:) - NIR1_cropped(:)).^2));
    ssim_nir = ssim(NIR1_cropped, NIR2_cropped);
    
    % Calculate statistics for RED bands
    correlation_red = corr2(RED1_cropped, RED2_cropped);
    mae_red = mean(abs(RED2_cropped(:) - RED1_cropped(:)));
    rmse_red = sqrt(mean((RED2_cropped(:) - RED1_cropped(:)).^2));
    ssim_red = ssim(RED1_cropped, RED2_cropped);
    
    % Display statistics
    fprintf('\nNIR Band Comparison:\n');
    fprintf('Correlation: %.4f, MAE: %.4f, RMSE: %.4f, SSIM: %.4f\n', ...
        correlation_nir, mae_nir, rmse_nir, ssim_nir);
    fprintf('\nRED Band Comparison:\n');
    fprintf('Correlation: %.4f, MAE: %.4f, RMSE: %.4f, SSIM: %.4f\n', ...
        correlation_red, mae_red, rmse_red, ssim_red);
    
    % Create histograms
    figure('Position', [100 100 1200 400]);
    
    % Histograms for NIR bands
    subplot(2,2,1)
    histogram(NIR1_cropped(:), 512, 'Normalization', 'probability');
    title('NIR Band - Image 1');
    xlabel('Values');
    ylabel('Relative Frequency');
    grid on;
    
    subplot(2,2,2)
    histogram(NIR2_cropped(:), 512, 'Normalization', 'probability');
    title('NIR Band - Image 2');
    xlabel('Values');
    ylabel('Relative Frequency');
    grid on;
    
    % Histograms for RED bands
    subplot(2,2,3)
    histogram(RED1_cropped(:), 512, 'Normalization', 'probability');
    title('RED Band - Image 1');
    xlabel('Values');
    ylabel('Relative Frequency');
    grid on;
    
    subplot(2,2,4)
    histogram(RED2_cropped(:), 512, 'Normalization', 'probability');
    title('RED Band - Image 2');
    xlabel('Values');
    ylabel('Relative Frequency');
    grid on;
    
catch err
    fprintf('Error occurred: %s\n', err.message);
    fprintf('Please adjust the cropping parameters if needed.\n');
end

%% 


% Example usage
s1_path = 'E:\crop_map\Data\Sentinel-1';
s2_path = 'E:\crop_map\Data\Sentinel-2';
shp_base_path = 'E:\crop_map\Data\RoI';
output_json_path = 'E:\crop_map\Data\DATAset\crop_dataset.json';

COCO_crop(s1_path, s2_path, shp_base_path, output_json_path);