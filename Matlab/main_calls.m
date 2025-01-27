main_input_folder = 'E:\crop_map\Data\RoI\Parcels_coordinates_INCDCSZ_txt';
output_folder = 'E:\crop_map\Data\RoI';
tif_file_path = 'D:\crop_mapping\data\Sentinel2_2023_Matei\Sentinel2_L2A_20230818.tif';

process_polygons(main_input_folder, output_folder, tif_file_path)

%% 
tif_file = 'E:\crop_map\Data\S2A_MSIL2A_20241108T092201_N0511_R093_T35TLL_20241108T123352_s2resampled(only bands).tif';
shapefile = "E:\crop_map\Data\RoI\2023\UTM\UTM_all_polygons_2023.shp";

visualize_crop_polygons(tif_file, shapefile)

