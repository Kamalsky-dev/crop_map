function visualize_crop_polygons(tif_file, shapefile)
    % Read the GeoTIFF image and get the spatial reference object
    [S2, R] = readgeoraster(tif_file);
    
    % Create RGB image
    red = S2(:,:,4);
    green = S2(:,:,3);
    blue = S2(:,:,2);
    RGBImage = cat(3, histeq(red), histeq(green), histeq(blue));
    
    % Create black canvas of the same size
    black_canvas = zeros(size(RGBImage), 'uint8');
    
    % Read shapefile
    S = shaperead(shapefile);
    
    % Create two subplot figures
    figure
    
    % Plot 1: Sentinel image with polygons
    subplot(1,2,1);
    imshow(RGBImage);
    title('Polygons overlaid on Sentinel image');
    hold on;
    
    % Plot 2: Black canvas with polygons
    subplot(1,2,2);
    imshow(black_canvas);
    title('Polygons on black canvas');
    hold on;
    
    % Process each polygon
    for i = 1:length(S)
        % Get UTM coordinates and remove NaN values
        x_utm = S(i).X(~isnan(S(i).X));
        y_utm = S(i).Y(~isnan(S(i).Y));
        
        % Only process if we have valid coordinates
        if ~isempty(x_utm) && ~isempty(y_utm)
            % Convert to pixel coordinates
            [col, row] = worldToIntrinsic(R, x_utm, y_utm);
            
            % Get color information
            r = S(i).rgb_r / 255;
            g = S(i).rgb_g / 255;
            b = S(i).rgb_b / 255;
            color = [r g b];
            
            % Plot on both subplots
            subplot(1,2,1);
            patch(col, row, color, 'EdgeColor', color);
            subplot(1,2,2);
            patch(col, row, color, 'EdgeColor', color);
        end
    end
    
    % Add information display
    subplot(1,2,1);
    text(10, 20, sprintf('Total polygons: %d', length(S)), ...
        'Color', 'white', 'BackgroundColor', 'black');
    
    subplot(1,2,2);
    text(10, 20, sprintf('Total polygons: %d', length(S)), ...
        'Color', 'white', 'BackgroundColor', 'black');
    
    % Display crop types and their colors in a legend
    unique_crops = unique({S.crop_name});
    figure
    hold on;
    
    % Create a dummy plot for legend
    for i = 1:length(unique_crops)
        idx = find(strcmp({S.crop_name}, unique_crops{i}), 1);
        color = [S(idx).rgb_r/255, S(idx).rgb_g/255, S(idx).rgb_b/255];
        plot([0 0], [0 0], 'Color', color, 'LineWidth', 3, 'DisplayName', unique_crops{i});
    end
    
    legend('Location', 'eastoutside');
    title('Crop Types');
    axis off;
    
    % Print summary
    fprintf('\nVisualization Summary:\n');
    fprintf('Image size: %dx%d pixels\n', size(RGBImage, 1), size(RGBImage, 2));
    fprintf('Number of polygons: %d\n', length(S));
    fprintf('Number of unique crops: %d\n', length(unique_crops));
    
    % Print each crop type and count
    fprintf('\nCrop counts:\n');
    for i = 1:length(unique_crops)
        count = sum(strcmp({S.crop_name}, unique_crops{i}));
        fprintf('%s: %d polygons\n', unique_crops{i}, count);
    end
end