function COCO_crop(s1_path, s2_path, shp_base_path, output_json_path)
    dataset = struct();
    
    % Initialize dataset info same as before
    dataset.dataset_info = struct();
    dataset.dataset_info.description = 'Crop classification dataset';
    dataset.dataset_info.utm_zone = '35N';
    dataset.dataset_info.pixel_resolution = 10;
    dataset.dataset_info.bands_s1 = {'VV', 'VH', 'VV/VH'};
    dataset.dataset_info.bands_s2 = {...
        'B2', 'B3', 'B4', 'B8', ...  % 10m bands
        'B5', 'B6', 'B7', 'B8A', 'B11', 'B12', ...  % 20m bands
        'B1', 'B9', ...  % 60m bands
        'NDVI'  % Additional index
    };
    
    % Create bands_resolution same as before
    resolutions = struct();
    resolutions.B2 = 10; resolutions.B3 = 10; resolutions.B4 = 10; resolutions.B8 = 10;
    resolutions.B5 = 20; resolutions.B6 = 20; resolutions.B7 = 20; 
    resolutions.B8A = 20; resolutions.B11 = 20; resolutions.B12 = 20;
    resolutions.B1 = 60; resolutions.B9 = 60;
    resolutions.NDVI = 10;
    
    dataset.dataset_info.bands_resolution = resolutions;
    dataset.dataset_info.train_ids = [];
    dataset.dataset_info.test_ids = [];
    
    % Initialize fields structure to store all unique fields
    fields_struct = struct();
    
    % Process data for each year (2020-2024)
    years = 2020:2024;
    
    for year = years
        % Construct shapefile path
        shp_path = fullfile(shp_base_path, num2str(year), 'UTM', ...
            sprintf('UTM_all_polygons_%d.shp', year));
        
        % Read shapefile
        if ~exist(shp_path, 'file')
            warning('Shapefile not found for year %d: %s', year, shp_path);
            continue;
        end
        
        shapes = shaperead(shp_path);
        
        % Get S1 and S2 images for this year
        s1_year_path = fullfile(s1_path, num2str(year));
        s2_year_path = fullfile(s2_path, num2str(year));
        
        s1_files = dir(fullfile(s1_year_path, 'S1_SAR_*.tif'));
        s2_files = dir(fullfile(s2_year_path, 'sentinel2_*.tif'));
        
        % Process each field (polygon)
        for i = 1:length(shapes)
            % Convert apia_code to string and handle potential missing or invalid values
            if isfield(shapes(i), 'apia_code')
                if isnumeric(shapes(i).apia_code)
                    apia_code = num2str(shapes(i).apia_code);
                else
                    apia_code = char(shapes(i).apia_code);
                end
            else
                apia_code = sprintf('field_%d_%d', year, i);
            end
            
            % Make valid field name
            field_id = matlab.lang.makeValidName(apia_code);
            
            % Remove NaN from coordinates
            x = shapes(i).X;
            y = shapes(i).Y;
            valid_idx = ~isnan(x) & ~isnan(y);
            x = x(valid_idx);
            y = y(valid_idx);
            
            % If this is a new field, initialize its structure
            if ~isfield(fields_struct, field_id)
                field_struct = struct();
                field_struct.field_id = apia_code;  % Keep original ID
                field_struct.coordinates = struct();
                field_struct.coordinates.utm = [x', y'];
                field_struct.yearly_data = struct();
                
                % Get pixel coordinates (using first available S2 image)
                if ~isempty(s2_files)
                    [~, R] = readgeoraster(fullfile(s2_year_path, s2_files(1).name));
                    [pixel_x, pixel_y] = worldToIntrinsic(R, x, y);
                    field_struct.coordinates.pixels = [pixel_x', pixel_y'];
                end
                
                fields_struct.(field_id) = field_struct;
            end
            
            % Initialize yearly data structure
            yearly_data = struct();
            yearly_data.crop_type = shapes(i).crop_name;
            
            % Process S1 observations
            s1_obs = struct('date', {}, 'path', {});
            for j = 1:length(s1_files)
                s1_date = extractDateFromFilename(s1_files(j).name);
                s1_obs(j).date = s1_date;
                s1_obs(j).path = s1_files(j).name;
            end
            yearly_data.observations.sentinel1 = s1_obs;
            
            % Process S2 observations
            s2_obs = struct('date', {}, 'path', {});
            for j = 1:length(s2_files)
                s2_date = extractDateFromFilename(s2_files(j).name);
                s2_obs(j).date = s2_date;
                s2_obs(j).path = s2_files(j).name;
            end
            yearly_data.observations.sentinel2 = s2_obs;
            
            % Add yearly data to field structure
            year_field = sprintf('y%d', year);
            fields_struct.(field_id).yearly_data.(year_field) = yearly_data;
        end
    end
    
    % Convert fields_struct to array
    fields_array = struct2cell(fields_struct);
    fields_array = [fields_array{:}];
    
    % Add fields to main structure
    dataset.fields = fields_array;
    
    % Save to JSON file
    json_str = jsonencode(dataset, 'PrettyPrint', true);
    fid = fopen(output_json_path, 'w');
    fprintf(fid, '%s', json_str);
    fclose(fid);
end

function date_str = extractDateFromFilename(filename)
    % Extract date from filename using regular expression
    if contains(filename, 'S1_SAR')
        pattern = 'S1_SAR_(\d{4}-\d{2}-\d{2})';
    else
        pattern = 'sentinel2_(\d{4}-\d{2}-\d{2})';
    end
    
    matches = regexp(filename, pattern, 'tokens');
    if ~isempty(matches)
        date_str = matches{1}{1};
    else
        date_str = '';
    end
end