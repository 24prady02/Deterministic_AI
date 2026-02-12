"""
Setup script for Deterministic AI Architecture
"""
from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

with open("requirements.txt", "r", encoding="utf-8") as fh:
    requirements = [line.strip() for line in fh if line.strip() and not line.startswith("#")]

setup(
    name="deterministic-ai",
    version="1.0.0",
    author="Your Name",
    author_email="your.email@example.com",
    description="Deterministic AI Architecture for HotpotQA Benchmarking",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/yourusername/deterministic-ai",
    packages=find_packages(),
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Science/Research",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
    ],
    python_requires=">=3.8",
    install_requires=requirements,
    entry_points={
        "console_scripts": [
            "evaluate-hotpotqa=evaluate_hotpotqa:main",
        ],
    },
)














