% Script to compare two multispectral images using SSIM band by band
% Specify the paths to your images here
image1_path = "E:\crop_map\Jupyter\predictions\S1_SAR_2022-08-08_filtered_predicted.tif";  % Replace with your first image path
image2_path = "E:\crop_map\Data\Sentinel-2\2022\sentinel2_2022-08-08.tif";  % Replace with your second image path

% Read the multispectral images
img1 = imread(image1_path);
img2 = imread(image2_path);

% Check if images have same dimensions
if ~isequal(size(img1), size(img2))
    error('Images must have the same dimensions');
end

% Get number of bands
if ndims(img1) == 3
    num_bands = size(img1, 3);
else
    num_bands = 1;
end

% Initialize array to store SSIM values
ssim_values = zeros(1, num_bands);

% Calculate SSIM for each band
for band = 1:num_bands
    if num_bands == 1
        band1 = img1;
        band2 = img2;
    else
        band1 = img1(:,:,band);
        band2 = img2(:,:,band);
    end
    
    % Convert to double precision (required for SSIM)
    band1 = im2double(band1)./10000;
    band2 = im2double(band2)./10000;
    
    % Calculate SSIM
    [ssim_val, ~] = ssim(band1, band2);
    ssim_values(band) = ssim_val;
end

% Calculate mean SSIM across all bands
mean_ssim = mean(ssim_values);

% Display results
fprintf('SSIM values for each band:\n');
for band = 1:num_bands
    fprintf('Band %d: %.4f\n', band, ssim_values(band));
end
fprintf('Mean SSIM across all bands: %.4f\n', mean_ssim);

% Optional: Create a bar plot of SSIM values
figure;
bar(ssim_values);
xlabel('Band Number');
ylabel('SSIM Value');
title('SSIM Values for Each Band');
grid on;
ylim([0 1]);  % SSIM values are between 0 and 1