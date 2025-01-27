import ee
import os
import pandas as pd
import geopandas as gpd
from datetime import datetime
import glob
from pathlib import Path
import requests
import time
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Button
import tempfile
import rasterio

class GEEProcessor:
    def __init__(self, year, output_dir='output'):
        """
        Initialize the GEE Processor
        
        Args:
            year (int): Year to process
            output_dir (str): Base directory for all outputs
        """
        self.year = year
        self.output_dir = output_dir
        self.create_output_directories()
        self.initialize_gee()
        self.current_preview = None
        self.processing_log = []
        
    def create_output_directories(self):
        """Create necessary output directories"""
        self.image_dir = os.path.join(self.output_dir, f'Sentinel-2/{self.year}')
        self.csv_dir = os.path.join(self.output_dir, 'reports')
        self.preview_dir = os.path.join(self.output_dir, 'previews')
        
        for directory in [self.image_dir, self.csv_dir, self.preview_dir]:
            Path(directory).mkdir(parents=True, exist_ok=True)
            
    def initialize_gee(self):
        """Initialize Google Earth Engine"""
        try:
            ee.Initialize()
            print("GEE initialized successfully")
        except Exception as e:
            print("Authentication required...")
            ee.Authenticate()
            ee.Initialize()
            print("Authentication successful!")

    def read_aoi(self, aoi_path):
        """
        Read and process the main AOI shapefile
        
        Args:
            aoi_path (str): Path to the AOI shapefile
        """
        # Read the shapefile
        aoi_gdf = gpd.read_file(aoi_path)
        self.aoi = ee.FeatureCollection(aoi_gdf.__geo_interface__)
        
        # Calculate ROI dimensions using Earth Engine
    def calculate_dimensions(self):
        """Calculate ROI dimensions with error margin"""
        # Get the bounding box in the UTM projection
        bbox = self.aoi.geometry().bounds()
        proj = ee.Projection('EPSG:32635')  # UTM Zone 35N
        
        # Add error margin to the transform operation
        bbox_proj = bbox.transform(proj, 1.0)  # Add 1 meter error margin
        coords = ee.List(bbox_proj.coordinates().get(0))
        
        # Get coordinates
        p1 = ee.List(coords.get(0))
        p2 = ee.List(coords.get(1))
        p3 = ee.List(coords.get(2))
        
        # Calculate width and height in meters
        width_m = ee.Number(p2.get(0)).subtract(p1.get(0)).abs()
        height_m = ee.Number(p3.get(1)).subtract(p1.get(1)).abs()
        
        # Convert to pixels (10m resolution)
        width_px = width_m.divide(10).round()
        height_px = height_m.divide(10).round()
        
        return width_px.getInfo(), height_px.getInfo()
        
    def read_polygons(self, polygon_dir):
        """
        Read all polygon shapefiles from specified directory
        
        Args:
            polygon_dir (str): Directory containing polygon shapefiles
        """
        shapefile_paths = glob.glob(os.path.join(polygon_dir, "*.shp"))
        self.polygons = []
        
        for path in shapefile_paths:
            gdf = gpd.read_file(path)
            ee_polygons = ee.FeatureCollection(gdf.__geo_interface__)
            self.polygons.append(ee_polygons)

    def get_sentinel2_collection(self, start_date, end_date):
        """Get Sentinel-2 collection for specified date range"""
        collection = (ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED')
                    .filterDate(start_date, end_date)
                    .filterBounds(self.aoi)
                    .filter(ee.Filter.lt('CLOUDY_PIXEL_PERCENTAGE', 60)))
        
        size = collection.size().getInfo()
        if size == 0:
            print(f"No images found between {start_date} and {end_date}")
            return None
        
        print(f"Found {size} images in date range")
        return collection

    def calculate_scl_stats(self, image):
        """Calculate cloud statistics using SCL band for ROI only"""
        # Clip first, then select SCL band
        scl = image.select('SCL').clip(self.aoi)
        
        # Define clear pixels (4=vegetation, 5=bare soil, 11=snow)
        clear_mask = scl.eq(4).Or(scl.eq(5)).Or(scl.eq(11))
        
        # Calculate percentage of clear pixels
        stats = clear_mask.reduceRegion(
            reducer=ee.Reducer.mean(),
            geometry=self.aoi.geometry(),
            scale=10,
            maxPixels=1e9,
            bestEffort=True
        )
        
        # Convert to percentage
        clear_percentage = ee.Number(stats.get('SCL')).multiply(100)
        return clear_percentage.getInfo()

    def get_preview_image(self, image):
        """Get RGB preview of the image and calculate exact ROI dimensions"""
        rgb_image = image.select(['B4', 'B3', 'B2']).clip(self.aoi)
        
        # Calculate exact dimensions of clipped image
        stats = rgb_image.select('B4').reduceRegion(
            reducer=ee.Reducer.minMax(),
            geometry=self.aoi.geometry(),
            scale=10,
            maxPixels=1e9,
            bestEffort=True
        )
        
        # Get projection information
        proj = rgb_image.select('B4').projection()
        
        # Calculate dimensions using the ROI bounds in the image's projection
        bounds = self.aoi.geometry().bounds().transform(proj, 1.0)
        coords = ee.List(bounds.coordinates().get(0))
        
        # Get corner coordinates
        min_point = ee.List(coords.get(0))
        max_point = ee.List(coords.get(2))
        
        # Calculate width and height in pixels
        width_px = ee.Number(max_point.get(0)).subtract(ee.Number(min_point.get(0))).abs().divide(10).round()
        height_px = ee.Number(max_point.get(1)).subtract(ee.Number(min_point.get(1))).abs().divide(10).round()
        
        print(f"\nExact ROI dimensions: {width_px.getInfo()}x{height_px.getInfo()} pixels")
        
        # Get the RGB visualization
        url = rgb_image.getThumbURL({
            'min': 0,
            'max': 3000,
            'dimensions': 1024,
            'format': 'png',
            'region': self.aoi.geometry(),
            'gamma': 1.2
        })
        
        response = requests.get(url)
        if response.status_code == 200:
            return response.content
        return None

    def display_preview(self, image_data, scl_percentage, date):
        """Display RGB preview and SCL stats, wait for user input"""
        plt.close('all')  # Close any existing windows
        
        # Read image and get its dimensions
        img = plt.imread(image_data)
        
        # Calculate window size based on screen resolution (80% of screen size)
        import tkinter as tk
        root = tk.Tk()
        screen_width = root.winfo_screenwidth()
        screen_height = root.winfo_screenheight()
        root.destroy()
        
        # Set figure size to 80% of screen size while maintaining aspect ratio
        fig_width = screen_width * 0.8 / 100  # Convert pixels to inches (dpi=100)
        fig_height = screen_height * 0.8 / 100
        
        fig = plt.figure(figsize=(fig_width, fig_height))
        ax = fig.add_subplot(111)
        
        # Display image with proper sizing
        ax.imshow(img)
        ax.axis('off')
        
        # Add title
        plt.title(f'Date: {date}\nClear pixels: {scl_percentage:.1f}%')
        
        # Add buttons with better positioning
        ax_accept = plt.axes([0.35, 0.02, 0.15, 0.05])
        ax_reject = plt.axes([0.55, 0.02, 0.15, 0.05])
        
        b_accept = Button(ax_accept, 'Accept', color='lightgreen')
        b_reject = Button(ax_reject, 'Reject', color='lightcoral')
        
        self.current_preview = {'accepted': None}
        
        def accept(event):
            self.current_preview['accepted'] = True
            plt.close('all')
            
        def reject(event):
            self.current_preview['accepted'] = False
            plt.close('all')
        
        b_accept.on_clicked(accept)
        b_reject.on_clicked(reject)
        
        # Adjust layout
        plt.subplots_adjust(left=0.1, right=0.9, top=0.9, bottom=0.1)
        plt.show()
        
        return self.current_preview['accepted']


    def resample_and_clip(self, image):
        """Resample all bands to 10m and clip to AOI"""
        bands_10m = ['B2', 'B3', 'B4', 'B8']
        bands_20m = ['B5', 'B6', 'B7', 'B8A', 'B11', 'B12']
        bands_60m = ['B1', 'B9']
        
        image_10m = image.select(bands_10m)
        image_20m = image.select(bands_20m).resample('bilinear').reproject(crs=image.select('B2').projection())
        image_60m = image.select(bands_60m).resample('bilinear').reproject(crs=image.select('B2').projection())
        
        final_image = image_10m.addBands(image_20m).addBands(image_60m).clip(self.aoi)
        
        # Get image dimensions
        info = final_image.getInfo()
        bands = info['bands']
        if bands:
            height = bands[0]['dimensions'][0]
            width = bands[0]['dimensions'][1]
            print(f"\nClipped image dimensions: {width}x{height} pixels")
        
        return final_image

    def calculate_ndvi(self, image):
        """Calculate NDVI for an image"""
        ndvi = image.normalizedDifference(['B8', 'B4']).rename('NDVI')
        return image.addBands(ndvi)

    def download_image(self, image, filename):
        """
        Download image as a single GeoTIFF with all bands
        
        Args:
            image (ee.Image): Image to download
            filename (str): Output filename
        """
        try:
            url = ee.data.makeDownloadUrl(ee.data.getDownloadId({
                'image': image,
                'scale': 10,
                'region': self.aoi.geometry(),
                'format': 'GEO_TIFF',
            }))
            
            response = requests.get(url)
            if response.status_code == 200:
                output_path = os.path.join(self.image_dir, f"{filename}.tif")
                with open(output_path, 'wb') as f:
                    f.write(response.content)
                print(f"Successfully downloaded image to: {output_path}")
                return True
            else:
                print(f"Failed to download image: HTTP {response.status_code}")
                return False
                
        except Exception as e:
            print(f"Error in download_image: {str(e)}")
            return False

    def process_sentinel2(self):
        """Process Sentinel-2 imagery for specified year"""
        start_date = f'{self.year}-01-01'
        end_date = f'{self.year}-12-31'
        
        # Initialize processing log
        log_columns = ['date', 'initial_cloud_percentage', 'scl_clear_percentage', 'manual_accepted', 'downloaded']
        processing_log = []
        
        start = datetime.strptime(start_date, '%Y-%m-%d')
        end = datetime.strptime(end_date, '%Y-%m-%d')
        
        current = start
        while current <= end:
            month_start = current.strftime('%Y-%m-%d')
            current = datetime(current.year + (current.month == 12), 
                            (current.month % 12) + 1, 
                            1)
            month_end = current.strftime('%Y-%m-%d')
            
            print(f"\nProcessing month: {month_start} to {month_end}")
            
            collection = self.get_sentinel2_collection(month_start, month_end)
            if collection is None:
                continue
                
            image_list = collection.toList(collection.size().getInfo())
            size = image_list.size().getInfo()
            
            for i in range(size):
                try:
                    image = ee.Image(image_list.get(i))
                    image_date = ee.Date(image.get('system:time_start')).format('YYYY-MM-dd').getInfo()
                    cloud_percentage = image.get('CLOUDY_PIXEL_PERCENTAGE').getInfo()
                    print(f"\nProcessing image from: {image_date}")
                    
                    # Wait for SCL calculation to complete before proceeding
                    scl_percentage = None
                    while scl_percentage is None:
                        try:
                            scl_percentage = self.calculate_scl_stats(image)
                            time.sleep(1)  # Add small delay to ensure completion
                        except Exception as e:
                            print(f"Error calculating SCL stats: {str(e)}")
                            time.sleep(2)  # Wait before retry
                    
                    print(f"SCL-based clear pixel percentage: {scl_percentage:.1f}%")
                    
                    # Get and display preview
                    preview_data = self.get_preview_image(image)
                    if preview_data:
                        with tempfile.NamedTemporaryFile(suffix='.png', delete=False) as tmp:
                            tmp.write(preview_data)
                            tmp_path = tmp.name
                        
                        accepted = self.display_preview(tmp_path, scl_percentage, image_date)
                        os.unlink(tmp_path)  # Clean up temporary file
                        
                        if accepted:
                            print("Image accepted - downloading...")
                            image = self.resample_and_clip(image)
                            image = self.calculate_ndvi(image)
                            downloaded = self.download_image(image, f'sentinel2_{image_date}')
                        else:
                            print("Image rejected by user")
                            downloaded = False
                    else:
                        print("Failed to generate preview")
                        accepted = False
                        downloaded = False
                    
                    # Log processing results
                    processing_log.append({
                        'date': image_date,
                        'initial_cloud_percentage': cloud_percentage,
                        'scl_clear_percentage': scl_percentage,
                        'manual_accepted': accepted,
                        'downloaded': downloaded
                    })
                    
                except Exception as e:
                    print(f"Error processing image: {str(e)}")
                    continue
        
        # Save processing log
        log_df = pd.DataFrame(processing_log)
        log_df.to_csv(os.path.join(self.csv_dir, f'processing_log_{self.year}.csv'), index=False)
        print(f"\nProcessing complete. Log saved to: processing_log_{self.year}.csv")

def main():
    year = 2024  # Specify the year to process
    processor = GEEProcessor(year=year, output_dir=r"E:/crop_map/Data")
    processor.read_aoi(r"E:\crop_map\Matlab\dump\selected_area_wgs84.shp")
    processor.process_sentinel2()

if __name__ == "__main__":
    main()