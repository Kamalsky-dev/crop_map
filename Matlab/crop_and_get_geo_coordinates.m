function crop_and_get_geo_coordinates(output_folder)
    % Read the GeoTIFF image and get the spatial reference object
    [S2, R] = readgeoraster("D:\crop_mapping\data\Sentinel2_2023_Matei\Sentinel2_L2A_20230108.tif");
    
    % Get the CRS info from the spatial reference object
    % This contains the UTM projection information from the Sentinel-2 data
    utm_proj = R.ProjectedCRS;
    
    % Create the geographic CRS (WGS84) reference
    geo_proj = geocrs(4326, 'Authority', 'EPSG');
    
    % Rest of the image processing code...
    red = S2(:,:,4);
    green = S2(:,:,3);
    blue = S2(:,:,2);
    RGBImage = cat(3, histeq(red), histeq(green), histeq(blue));
    
    imshow(RGBImage);
    title('Select a Crop Area and Double-Click Inside It to Finalize');
    
    h = drawrectangle;
    wait(h);
    
    pos = round(h.Position);
    
    % Convert pixel coordinates to UTM coordinates
    topLeft = [pos(1), pos(2)];
    topRight = [pos(1) + pos(3), pos(2)];
    bottomLeft = [pos(1), pos(2) + pos(4)];
    bottomRight = [pos(1) + pos(3), pos(2) + pos(4)];
    
    [geoX, geoY] = intrinsicToWorld(R, [topLeft(1), topRight(1), bottomLeft(1), bottomRight(1)], ...
        [topLeft(2), topRight(2), bottomLeft(2), bottomRight(2)]);
    
    % Order points (UTM coordinates)
    x_utm = [geoX(1), geoX(2), geoX(4), geoX(3), geoX(1)];
    y_utm = [geoY(1), geoY(2), geoY(4), geoY(3), geoY(1)];
    
    % Convert to WGS84 using the projection info from the data
    [lat, lon] = projinv(utm_proj, x_utm, y_utm);
    
    % Create output folder if needed
    if ~exist(output_folder, 'dir')
        mkdir(output_folder)
    end
    
    % 1. Save UTM version
    S_utm = struct('Geometry', 'Polygon', ...
        'BoundingBox', [min(x_utm), min(y_utm); max(x_utm), max(y_utm)], ...
        'X', x_utm', ...
        'Y', y_utm', ...
        'Name', 'Selected_Area');
    
    utm_output_file = fullfile(output_folder, 'selected_area_utm');
    shapewrite(S_utm, utm_output_file);
    
    % Write UTM .prj file using the CRS from the data
    utm_prj_file = [utm_output_file '.prj'];
    writeProjectionFile(utm_prj_file, utm_proj);
    
    % 2. Save WGS84 version
    S_wgs84 = struct('Geometry', 'Polygon', ...
        'BoundingBox', [min(lon), min(lat); max(lon), max(lat)], ...
        'X', lon', ...
        'Y', lat', ...
        'Name', 'Selected_Area');
    
    wgs84_output_file = fullfile(output_folder, 'selected_area_wgs84');
    shapewrite(S_wgs84, wgs84_output_file);
    
    % Write WGS84 .prj file using the geographic CRS
    wgs84_prj_file = [wgs84_output_file '.prj'];
    writeProjectionFile(wgs84_prj_file, geo_proj);
    
    % 3. Save KML version as a polygon with specified colors
    kml_output_file = fullfile(output_folder, 'selected_area.kml');
    kmlwrite(kml_output_file, lat', lon', 'Name', 'Selected_Area', ...
        'FaceColor', 'cyan', 'EdgeColor', 'yellow');
    
    % 4. Create and save WKT formats
    % WKT for UTM coordinates
    utm_wkt = createWKT(x_utm, y_utm, 'UTM');
    utm_wkt_file = fullfile(output_folder, 'selected_area_utm.wkt');
    writeWKTFile(utm_wkt_file, utm_wkt);
    
    % WKT for WGS84 coordinates
    wgs84_wkt = createWKT(lon, lat, 'WGS84');
    wgs84_wkt_file = fullfile(output_folder, 'selected_area_wgs84.wkt');
    writeWKTFile(wgs84_wkt_file, wgs84_wkt);
    
    % Display results
    fprintf('\nUTM Coordinates:\n');
    fprintf('North Bound (UTM Y): %f m\n', max(y_utm));
    fprintf('South Bound (UTM Y): %f m\n', min(y_utm));
    fprintf('West Bound (UTM X): %f m\n', min(x_utm));
    fprintf('East Bound (UTM X): %f m\n', max(x_utm));
    
    fprintf('\nWGS84 Geographic Coordinates:\n');
    fprintf('North Latitude: %f°\n', max(lat));
    fprintf('South Latitude: %f°\n', min(lat));
    fprintf('West Longitude: %f°\n', min(lon));
    fprintf('East Longitude: %f°\n', max(lon));
    
    fprintf('\nFiles saved:\n');
    fprintf('UTM Shapefile: %s\n', [utm_output_file '.shp']);
    fprintf('UTM Projection: %s\n', utm_prj_file);
    fprintf('WGS84 Shapefile: %s\n', [wgs84_output_file '.shp']);
    fprintf('WGS84 Projection: %s\n', wgs84_prj_file);
    fprintf('UTM WKT: %s\n', utm_wkt_file);
    fprintf('WGS84 WKT: %s\n', wgs84_wkt_file);
    
    % Display WKT strings
    fprintf('\nUTM WKT:\n%s\n', utm_wkt);
    fprintf('\nWGS84 WKT:\n%s\n', wgs84_wkt);
end

% Helper function to write projection files
function writeProjectionFile(filename, proj)
    % Get the WKT string from the projection object
    wkt = proj.wktstring;
    
    % Write to file
    fid = fopen(filename, 'w');
    fprintf(fid, '%s', wkt);
    fclose(fid);
end

% Helper function to create WKT string for a polygon
function wkt = createWKT(x, y, type)
    % Start the WKT string
    wkt = 'POLYGON ((';
    
    % Add coordinates
    coords = '';
    for i = 1:length(x)
        if i > 1
            coords = [coords ', '];
        end
        coords = [coords sprintf('%.6f %.6f', x(i), y(i))];
    end
    
    % Complete the WKT string
    wkt = [wkt coords '))'];
    
    % Add SRID for WGS84 if applicable
    if strcmp(type, 'WGS84')
        wkt = ['SRID=4326;' wkt];
    end
end

% Helper function to write WKT to file
function writeWKTFile(filename, wkt)
    fid = fopen(filename, 'w');
    fprintf(fid, '%s', wkt);
    fclose(fid);
end