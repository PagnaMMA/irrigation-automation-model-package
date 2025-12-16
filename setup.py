from setuptools import setup, find_packages

# Read requirements
with open('requirements.txt') as f:
    requirements = f.read().splitlines()

setup(
    name="irrigation-model",
    version="0.1.2",
    author="Mohamed A. Mouliom Pagna",
    author_email="mohamed.mouliom@aims-cameroon.org",
    description="A machine learning model for irrigation auotomation based on soil moisture and weather data.",
    long_description=open('README.md').read(),
    long_description_content_type="text/markdown",
    url="https://github.com/PagnaMMA/irrigation-automation-model-package",
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    package_data={
        "irrigation_model": ["*.pkl", "*.joblib", "*.h5"],
    },
    include_package_data=True,
    install_requires=requirements,
    python_requires=">=3.8",
    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
    ],
)