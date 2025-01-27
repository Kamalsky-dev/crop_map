from setuptools import setup, find_packages

setup(
    name="satellite_dataset", 
    version="1.0.0",
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    python_requires=">=3.7",
    install_requires=[
        "numpy",
        "torch",
        "rasterio",
        "tqdm",
        "matplotlib",
        "psutil",
        "pytest" 
    ]
)