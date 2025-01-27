

[img1, R1] = readgeoraster("E:\crop_map\Data\Sentinel-2\2022\sentinel2_2022-07-22.tif"); % 801x451 Google
[img2, R2] = readgeoraster("E:\crop_map\Data\NDVI\S2A_MSIL2A_20220722_all_bands.tif"); % 816x450 Snap

% Convert to single precision
img1 = single(img1);
img2 = single(img2);

% Extract NIR and RED bands (adjust band numbers if needed)
factor = 0.0001;
offset = -0.1;

% Image 1 bands
NIR1 = img1(:,:,4)*factor ;
RED1 = img1(:,:,3)*factor ;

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
% Your existing code
[img1, R1] = readgeoraster("E:\crop_map\Data\NDVI\S2A_MSIL2A_20220722_ndvi_SNAP.tif");
[img2, R2] = readgeoraster("E:\crop_map\Data\NDVI\S2A_MSIL2A_20220722_all_bands.tif");
ndvi1 = img1(:,:,1);
img2 = single(img2);
RED = img2(:,:,4);
NIR = img2(:,:,8);
ndvi2 = (NIR-RED)./(NIR+RED);

% Reshape matrices to vectors and remove any NaN values
ndvi1_vec = ndvi1(:);
ndvi2_vec = ndvi2(:);
valid_idx = ~isnan(ndvi1_vec) & ~isnan(ndvi2_vec);
ndvi1_vec = ndvi1_vec(valid_idx);
ndvi2_vec = ndvi2_vec(valid_idx);

% Perform linear regression
% y = x*b + a, where y is ndvi1 and x is ndvi2
X = [ndvi2_vec, ones(size(ndvi2_vec))];
params = X \ ndvi1_vec;

% Extract parameters
b = params(1);  % factor
a = params(2);  % offset

% Calculate predicted values and error metrics
ndvi1_pred = ndvi2_vec * b + a;
rmse = sqrt(mean((ndvi1_vec - ndvi1_pred).^2));
r2 = 1 - sum((ndvi1_vec - ndvi1_pred).^2) / sum((ndvi1_vec - mean(ndvi1_vec)).^2);

% Display results
fprintf('Factor (b): %.4f\n', b);
fprintf('Offset (a): %.4f\n', a);
fprintf('RMSE: %.4f\n', rmse);
fprintf('R-squared: %.4f\n', r2);

% Scatter plot
figure;
scatter(ndvi2_vec, ndvi1_vec, '.', 'blue');
hold on;
plot(ndvi2_vec, ndvi1_pred, 'red', 'LineWidth', 2);
xlabel('NDVI2 (calculated)');
ylabel('NDVI1 (SNAP)');
title('NDVI Comparison');
legend('Data points', 'Linear fit');
grid on;
