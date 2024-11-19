function crop_and_get_geo_coordinates(output_folder)
    % Read the GeoTIFF image and get the spatial reference object
    [S2, R] = readgeoraster("D:\crop_mapping\data\Sentinel2_2023_Matei\Sentinel2_L2A_20230523.tif");

    % Extract and equalize the RGB bands
    red = S2(:,:,4);
    green = S2(:,:,3);
    blue = S2(:,:,2);
    RGBImage = cat(3, histeq(red), histeq(green), histeq(blue));

    % Display the histogram-equalized image
    imshow(RGBImage);
    title('Select a Crop Area and Double-Click Inside It to Finalize');

    % Interactively draw and finalize the cropping rectangle
    h = drawrectangle;
    wait(h);

    % Extract position and round it to integer values for cropping
    pos = round(h.Position);

    % Convert pixel coordinates of the crop corners to geo-coordinates
    topLeft = [pos(1), pos(2)];
    topRight = [pos(1) + pos(3), pos(2)];
    bottomLeft = [pos(1), pos(2) + pos(4)];
    bottomRight = [pos(1) + pos(3), pos(2) + pos(4)];
    [geoX, geoY] = intrinsicToWorld(R, [topLeft(1), topRight(1), bottomLeft(1), bottomRight(1)], ...
        [topLeft(2), topRight(2), bottomLeft(2), bottomRight(2)]);

    % Conversion to WGS84 if needed using projinv
    proj = projcrs(32635, 'Authority', 'EPSG');
    [lat, lon] = projinv(proj, geoX, geoY);

    % Order the points to form a rectangle
    lat = [lat(1), lat(2), lat(4), lat(3), lat(1)];
    lon = [lon(1), lon(2), lon(4), lon(3), lon(1)];

    % Create the WKT polygon string
    polygon_coords = arrayfun(@(x, y) sprintf('%f %f', x, y), lon, lat, 'UniformOutput', false);
    polygon_string = sprintf('POLYGON ((%s))', strjoin(polygon_coords, ', '));

    % Display results formatted for Snap Software
    fprintf('North Latitude Bound: %f\n', max(lat));
    fprintf('South Latitude Bound: %f\n', min(lat));
    fprintf('West Longitude Bound: %f\n', min(lon));
    fprintf('East Longitude Bound: %f\n', max(lon));
    fprintf('Polygon WKT: %s\n', polygon_string);
    fprintf('SW: %f,%f\n', min(lat), min(lon));
    fprintf('NE: %f,%f\n', max(lat), max(lon));

    % Create shapefile structure
    S = struct('Geometry', 'Polygon', ...
               'BoundingBox', [min(lon), min(lat); max(lon), max(lat)], ...
               'Lon', lon', ...
               'Lat', lat', ...
               'Name', 'Selected_Area');

    % Create attribute table
    S.Name = 'Selected_Area';
    
    % Ensure output folder exists
    if ~exist(output_folder, 'dir')
        mkdir(output_folder)
    end
    
    % Define output shapefile path
    output_file = fullfile(output_folder, 'selected_area.shp');
    
    % Write shapefile
    shapewrite(S, output_file);
    
    fprintf('Shapefile saved to: %s\n', output_file);
end