function combine_polygons(input_folder, output_file)
    % Create lookup table from the provided information
    lookup = create_lookup_table();
    
    % Get list of all .shp files in the folder
    files = dir(fullfile(input_folder, '*.shp'));
    
    if isempty(files)
        error('No shapefiles found in the specified folder');
    end
    
    % Initialize empty arrays to store all shapes
    all_shapes = [];
    unknown_codes = {};
    
    % Process each shapefile
    for i = 1:length(files)
        % Extract APIA code from filename
        [~, filename, ~] = fileparts(files(i).name);
        parts = split(filename, '_');
        if length(parts) >= 2
            apia_code = str2double(parts{2});
            
            % Check if APIA code exists in lookup table
            idx = find([lookup.apia_code] == apia_code);
            
            if isempty(idx)
                unknown_codes{end+1} = num2str(apia_code);
                continue;
            end
            
            % Read current shapefile
            current_file = fullfile(files(i).folder, files(i).name);
            S = shaperead(current_file);
            
            % Remove the Color field if it exists
            if isfield(S, 'Color')
                S = rmfield(S, 'Color');
            end
            
            % Add crop information to each shape
            for j = 1:length(S)
                S(j).crop_name = lookup(idx).name;
                S(j).apia_code = lookup(idx).apia_code;
                S(j).label = lookup(idx).label;
                S(j).rgb_r = lookup(idx).rgb(1);
                S(j).rgb_g = lookup(idx).rgb(2);
                S(j).rgb_b = lookup(idx).rgb(3);
                S(j).hex_color = rgb2hex(lookup(idx).rgb);
            end
            
            % Append to combined array
            if isempty(all_shapes)
                all_shapes = S;
            else
                all_shapes = [all_shapes; S];
            end
        end
    end
    
    if isempty(all_shapes)
        error('No valid shapefiles were processed');
    end
    
    % Calculate new bounding box
    all_X = [all_shapes.X];
    all_Y = [all_shapes.Y];
    all_X = all_X(~isnan(all_X));
    all_Y = all_Y(~isnan(all_Y));
    
    bbox = [min(all_X), min(all_Y);
            max(all_X), max(all_Y)];
    
    % Update bounding box for all shapes
    for i = 1:length(all_shapes)
        all_shapes(i).BoundingBox = bbox;
    end
    
    % Write combined shapefile
    [output_path, ~, ~] = fileparts(output_file);
    if ~exist(output_path, 'dir') && ~isempty(output_path)
        mkdir(output_path);
    end
    
    shapewrite(all_shapes, output_file);
    
    % Copy projection file from first shapefile
    first_prj = strrep(fullfile(files(1).folder, files(1).name), '.shp', '.prj');
    if exist(first_prj, 'file')
        copyfile(first_prj, strrep(output_file, '.shp', '.prj'));
    end
    
    % Report results
    fprintf('Successfully combined %d shapefiles into: %s\n', length(files), output_file);
    if ~isempty(unknown_codes)
        fprintf('Warning: The following APIA codes were not found in the lookup table:\n');
        fprintf('%s\n', unknown_codes{:});
    end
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

function hex = rgb2hex(rgb)
    % Convert RGB values to hex color code
    hex = sprintf('#%02X%02X%02X', rgb(1), rgb(2), rgb(3));
end