import ee
import os
import geopandas as gpd
import requests
from datetime import datetime
import numpy as np
import rasterio
from rasterio.merge import merge
import scipy.ndimage as ndimage
import glob

def initialize_gee():
    """Initialize Google Earth Engine"""
    try:
        ee.Initialize()
        print("GEE initialized successfully")
    except Exception as e:
        print("Authentication required...")
        ee.Authenticate()
        ee.Initialize()
        print("Authentication successful!")

def apply_lee_filter(band, window_size=7):
    """Apply Lee speckle filter to the image band"""
    mean = ndimage.uniform_filter(band, size=window_size)
    mean_square = ndimage.uniform_filter(band**2, size=window_size)
    variance = mean_square - mean**2
    
    # Calculate weights
    overall_variance = variance.mean()
    weights = variance / (variance + overall_variance)
    
    # Apply filter
    filtered = mean + weights * (band - mean)
    return filtered

def check_image_quality(image, roi_geometry):
    """Check if image has sufficient valid data over ROI"""
    try:
        # First check for NaN values
        is_not_nan = image.select(['VV', 'VH']).mask()
        nan_stats = is_not_nan.reduceRegion(
            reducer=ee.Reducer.mean(),
            geometry=roi_geometry,
            scale=10,
            maxPixels=1e9,
            bestEffort=True
        ).getInfo()
        
        if nan_stats is None or 'VV' not in nan_stats or 'VH' not in nan_stats:
            print("Warning: Could not compute NaN statistics")
            return False
            
        vv_not_nan = nan_stats['VV'] if nan_stats['VV'] is not None else 0
        vh_not_nan = nan_stats['VH'] if nan_stats['VH'] is not None else 0
        
        print(f"Non-NaN pixel percentages - VV: {vv_not_nan*100:.1f}%, VH: {vh_not_nan*100:.1f}%")
        
        # If more than 20% NaN values in either band, reject the image
        if vv_not_nan < 0.8 or vh_not_nan < 0.8:
            print("Too many NaN values, rejecting image")
            return False
            
        # Then check for zero/near-zero values in natural units
        image_natural = ee.Image.constant(10).pow(image.divide(10))
        valid_pixels = image_natural.select(['VV', 'VH']).gt(0.0001)
        
        zero_stats = valid_pixels.reduceRegion(
            reducer=ee.Reducer.mean(),
            geometry=roi_geometry,
            scale=10,
            maxPixels=1e9,
            bestEffort=True
        ).getInfo()
        
        if zero_stats is None or 'VV' not in zero_stats or 'VH' not in zero_stats:
            print("Warning: Could not compute zero value statistics")
            return False
            
        vv_nonzero = zero_stats['VV'] if zero_stats['VV'] is not None else 0
        vh_nonzero = zero_stats['VH'] if zero_stats['VH'] is not None else 0
        
        print(f"Non-zero pixel percentages - VV: {vv_nonzero*100:.1f}%, VH: {vh_nonzero*100:.1f}%")
        
        # If more than 20% zero values in either band, reject the image
        if vv_nonzero < 0.8 or vh_nonzero < 0.8:
            print("Too many zero/near-zero values, rejecting image")
            return False
            
        return True
        
    except Exception as e:
        print(f"Error in quality check: {str(e)}")
        return False

def get_unique_dates(collection):
    """Get unique dates from the collection to avoid duplicates"""
    try:
        # Get list of dates
        dates = collection.aggregate_array('system:time_start').getInfo()
        
        # Convert to datetime objects and get unique dates
        unique_dates = sorted(list(set([datetime.fromtimestamp(d/1000).strftime('%Y-%m-%d') for d in dates])))
        
        return unique_dates
    except Exception as e:
        print(f"Error getting unique dates: {str(e)}")
        return []

def download_sentinel1_images(year):
    """Download all Sentinel-1 images for a specified year"""
    # Initialize GEE
    initialize_gee()
    roi_path = r"E:\crop_map\Matlab\dump\selected_area_wgs84.shp"
    # Set paths
    base_output_dir = r"E:/crop_map/Data/Sentinel-1"
    year_output_dir = os.path.join(base_output_dir, str(year))
    
    # Ensure output directory exists
    os.makedirs(year_output_dir, exist_ok=True)
    
    # Read shapefile and convert to ee.Geometry
    gdf = gpd.read_file(roi_path)
    roi_geometry = ee.Geometry(gdf.geometry.union_all().__geo_interface__)
    
    # Set date range for the specified year
    start_date = f'{year}-01-01'
    end_date = f'{year}-12-31'
    
    # Create and filter the Sentinel-1 image collection
    s1_collection = (ee.ImageCollection('COPERNICUS/S1_GRD')
        .filterDate(start_date, end_date)
        .filterBounds(roi_geometry)
        .filter(ee.Filter.listContains('transmitterReceiverPolarisation', 'VV'))
        .filter(ee.Filter.listContains('transmitterReceiverPolarisation', 'VH')))
    
    # Get unique dates
    unique_dates = get_unique_dates(s1_collection)
    print(f"Found {len(unique_dates)} unique dates for year {year}")
    
    # Process each unique date
    for date in unique_dates:
        try:
            print(f"\nProcessing date: {date}")
            
            # Get image for this date
            daily_image = (s1_collection
                .filterDate(date, ee.Date(date).advance(1, 'day'))
                .first()
                .select(['VV', 'VH'])
                .clip(roi_geometry))
            
            # Check image quality
            if not check_image_quality(daily_image, roi_geometry):
                print(f"Skipping date {date} due to insufficient valid data")
                continue
            
            # Add VH/VV ratio band (in dB, subtraction is equivalent to ratio)
            daily_image = daily_image.addBands(
                daily_image.select('VH').subtract(daily_image.select('VV')).rename('VH_VV_ratio')
            )
            
            # Create output filename
            output_file = os.path.join(year_output_dir, f"S1_SAR_{date}_filtered.tif")
            
            # Download image
            url = ee.data.makeDownloadUrl(ee.data.getDownloadId({
                'image': daily_image,
                'scale': 10,
                'region': roi_geometry,
                'format': 'GEO_TIFF',
            }))
            
            response = requests.get(url)
            if response.status_code == 200:
                # Save temporary unfiltered image
                temp_file = os.path.join(year_output_dir, "temp.tif")
                with open(temp_file, 'wb') as f:
                    f.write(response.content)
                
                # Apply Lee filter
                with rasterio.open(temp_file) as src:
                    meta = src.meta.copy()
                    vv = apply_lee_filter(src.read(1))
                    vh = apply_lee_filter(src.read(2))
                    ratio = apply_lee_filter(src.read(3))
                    
                    # Save filtered image
                    with rasterio.open(output_file, 'w', **meta) as dst:
                        dst.write(vv, 1)
                        dst.write(vh, 2)
                        dst.write(ratio, 3)
                
                # Remove temporary file
                os.remove(temp_file)
                print(f"Successfully processed image for date: {date}")
            else:
                print(f"Failed to download image for date {date}: HTTP {response.status_code}")
                
        except Exception as e:
            print(f"Error processing image for date {date}: {str(e)}")
            continue

if __name__ == "__main__":
    import sys
    
    # Specify the year here
    YEAR = 2024
    
    try:
        download_sentinel1_images(YEAR)
        print(f"Completed downloading Sentinel-1 images for {YEAR}")
        sys.exit(0)  # Ensure clean exit after completion
    except Exception as e:
        print(f"Error during download: {str(e)}")
        sys.exit(1)  # Exit with error code if something goes wrong