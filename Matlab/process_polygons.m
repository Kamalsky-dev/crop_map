function process_polygons(main_input_folder, output_folder, tif_file_path)
    % Main function to process polygon data and create shapefiles
    [img, R] = readgeoraster(tif_file_path);
    utm_proj = R.ProjectedCRS;
    geo_proj = geocrs(4326, 'Authority', 'EPSG');
    rgb_img = create_rgb_image(img);
    lookup = create_lookup_table();
    
    year_folders = dir(fullfile(main_input_folder, 'Parcels_coordinates_INCDCSZ_*_txt'));
    
    for i = 1:length(year_folders)
        % Extract year from folder name
        folder_name = year_folders(i).name;
        year = extract_year_from_folder(folder_name);
        
        % Create year folder and CRS subfolders
        year_output_folder = fullfile(output_folder, year);
        utm_folder = fullfile(year_output_folder, 'UTM');
        wgs_folder = fullfile(year_output_folder, 'WGS');
        
        % Create all necessary folders
        folders_to_create = {year_output_folder, utm_folder, wgs_folder};
        for f = 1:length(folders_to_create)
            if ~exist(folders_to_create{f}, 'dir')
                mkdir(folders_to_create{f});
            end
        end
        
        % Process all txt files in the year folder
        process_year_folder(fullfile(main_input_folder, folder_name), ...
            utm_folder, wgs_folder, R, utm_proj, geo_proj, rgb_img, lookup);
        
        % Combine UTM files
        combine_polygons(utm_folder, 'UTM_*.shp', ...
            fullfile(utm_folder, ['UTM_all_polygons_' year '.shp']));
        
        % Combine WGS files
        combine_polygons(wgs_folder, 'WGS_*.shp', ...
            fullfile(wgs_folder, ['WGS_all_polygons_' year '.shp']));
    end
end

function process_year_folder(input_folder, utm_folder, wgs_folder, R, utm_proj, geo_proj, rgb_img, lookup)
    % Process all txt files in a year folder
    txt_files = dir(fullfile(input_folder, '*.txt'));
    
    figure('Visible', 'off');
    imshow(rgb_img);
    hold on;
    
    for i = 1:length(txt_files)
        % Extract patch and APIA numbers from filename
        [patch_num, apia_code] = extract_file_info(txt_files(i).name);
        
        % Read coordinates from txt file
        coords = readmatrix(fullfile(txt_files(i).folder, txt_files(i).name));
        
        % Plot polygon on image
        plot(coords(:,1), coords(:,2), 'r-', 'LineWidth', 2);
        
        % Convert pixel coordinates to UTM using intrinsicToWorld
        [utm_x, utm_y] = intrinsicToWorld(R, coords(:,1), coords(:,2));
        
        % Convert UTM to WGS84
        [lat, lon] = projinv(utm_proj, utm_x, utm_y);
        
        % Create and save UTM shapefile
        create_shapefile(utm_x, utm_y, patch_num, apia_code, lookup, ...
            utm_folder, 'UTM', utm_proj);
        
        % Create and save WGS84 shapefile
        create_shapefile(lon, lat, patch_num, apia_code, lookup, ...
            wgs_folder, 'WGS', geo_proj);
    end
    
    close(gcf);
end
function create_shapefile(x, y, patch_num, apia_code, lookup, output_folder, prefix, proj)
    % Create and save a shapefile with all required attributes
    
    % Find crop information from lookup table
    idx = find([lookup.apia_code] == apia_code);
    if isempty(idx)
        warning('APIA code %d not found in lookup table', apia_code);
        return;
    end
    
    % Create structure for shapefile
    S = struct('Geometry', 'Polygon', ...
        'BoundingBox', [min(x), min(y); max(x), max(y)], ...
        'X', x, ...
        'Y', y, ...
        'crop_name', lookup(idx).name, ...
        'apia_code', lookup(idx).apia_code, ...
        'label', lookup(idx).label, ...
        'rgb_r', lookup(idx).rgb(1), ...
        'rgb_g', lookup(idx).rgb(2), ...
        'rgb_b', lookup(idx).rgb(3), ...
        'hex_color', rgb2hex(lookup(idx).rgb));
    
    % Save shapefile
    output_file = fullfile(output_folder, sprintf('%s_%d_%d', prefix, patch_num, apia_code));
    shapewrite(S, output_file);
    
    % Write projection file
    write_prj_file([output_file '.prj'], proj);
end

function combine_polygons(folder_path, pattern, output_file)
    % Combines all shapefiles matching the pattern in the folder
    files = dir(fullfile(folder_path, pattern));
    
    if isempty(files)
        warning('No shapefiles found matching pattern: %s', pattern);
        return;
    end
    
    % Initialize array for all shapes
    all_shapes = [];
    
    % Read and combine all shapefiles
    for i = 1:length(files)
        S = shaperead(fullfile(files(i).folder, files(i).name));
        if isempty(all_shapes)
            all_shapes = S;
        else
            all_shapes = [all_shapes; S];
        end
    end
    
    % Calculate new bounding box for combined shapes
    all_X = [all_shapes.X];
    all_Y = [all_shapes.Y];
    all_X = all_X(~isnan(all_X));
    all_Y = all_Y(~isnan(all_Y));
    bbox = [min(all_X), min(all_Y); max(all_X), max(all_Y)];
    
    % Update bounding box for all shapes
    for i = 1:length(all_shapes)
        all_shapes(i).BoundingBox = bbox;
    end
    
    % Save combined shapefile
    shapewrite(all_shapes, output_file);
    
    % Copy projection file from first shapefile
    first_prj = strrep(fullfile(files(1).folder, files(1).name), '.shp', '.prj');
    if exist(first_prj, 'file')
        copyfile(first_prj, strrep(output_file, '.shp', '.prj'));
    end
end

function rgb_img = create_rgb_image(img)
    % Create RGB visualization from multi-band image
    % Assuming standard Sentinel-2 band order
    red = img(:,:,4);
    green = img(:,:,3);
    blue = img(:,:,2);
    
    % Enhance contrast using histogram equalization
    rgb_img = cat(3, histeq(red), histeq(green), histeq(blue));
end

function [patch_num, apia_code] = extract_file_info(filename)
    % Extract patch number and APIA code from filename (e.g., '25_101.txt')
    [~, name, ~] = fileparts(filename);
    parts = split(name, '_');
    patch_num = str2double(parts{1});
    apia_code = str2double(parts{2});
end

function year = extract_year_from_folder(folder_name)
    % Extract year from folder name (e.g., 'Parcels_coordinates_INCDCSZ_2020_txt')
    pattern = '\d{4}';
    matches = regexp(folder_name, pattern, 'match');
    year = matches{1};
end

function write_prj_file(filename, proj)
    % Write projection information to .prj file
    fid = fopen(filename, 'w');
    fprintf(fid, '%s', proj.wktstring);
    fclose(fid);
end

function hex = rgb2hex(rgb)
    % Convert RGB values to hex color code
    hex = sprintf('#%02X%02X%02X', rgb(1), rgb(2), rgb(3));
end

function lookup = create_lookup_table()
    % Create structure array with crop information
    lookup = struct(...
        'name', {
            'Common winter wheat', 'Common spring wheat', 'Corn', 'Peas', ...
            'Late potatoes', 'Other potato crop', 'Potatoes for seed', 'Potatoes for seed', ...
            'Sugar beets', 'Temporal grassland', 'Alfalfa_1', 'Permanent grassland', ...
            'Corn silage', 'Soybean', 'Alfalfa_2', 'Winter rapeseed', 'Sunflower'
        }, ...
        'apia_code', {
            101, 1010, 108, 151, 253, 254, 255, 2557, 3017, 450, 9748, ...
            606, 131, 2037, 9747, 202, 123
        }, ...
        'label', {
            1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17
        }, ...
        'rgb', {
            [165,112,0], [217,181,107], [255,211,0], [84,255,0], ...
            [112,38,1], [125,46,7], [180,112,91], [189,125,106], ...
            [167,0,228], [233,255,191], [255,165,226], [233,255,191], ...
            [255,211,0], [38,112,0], [255,165,226], [209,255,0], [255,255,0]
        });
end