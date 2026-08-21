#!/usr/bin/env python3
"""
Setup script for Heart Disease AI Platform
"""

import os

from setuptools import setup

HERE = os.path.dirname(os.path.abspath(__file__))


# Was README_github.md, which does not exist in this repo, so the description
# always fell back to the one-line placeholder.
def read_readme():
    with open(os.path.join(HERE, 'README.md'), 'r', encoding='utf-8') as f:
        return f.read()


# Was requirements_github.txt, which does not exist either, so install_requires
# came out empty and pip installed the package with no dependencies at all.
def read_requirements():
    with open(os.path.join(HERE, 'requirements.txt'), 'r', encoding='utf-8') as f:
        return [
            line.strip() for line in f
            if line.strip() and not line.startswith('#')
        ]


setup(
    name="heart-disease-ai-platform",
    version="1.0.0",
    author="Krrisha Patel",
    url="https://github.com/krrishapatel/Heart-Disease-AI-Platform",
    description="Advanced cardiac risk assessment system with explainable AI",
    long_description=read_readme(),
    long_description_content_type="text/markdown",
    # There is no package directory here, just two top-level modules.
    # find_packages() returned an empty list, so nothing was installed and the
    # console scripts below could not import their entry points.
    py_modules=["heart_disease_ai_platform", "demo_heart_disease"],
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Healthcare Industry",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Programming Language :: Python :: 3.12",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Scientific/Engineering :: Medical Science Apps.",
    ],
    # 3.10 and 3.12 are what CI runs. 3.9 was claimed but never tested.
    python_requires=">=3.10",
    install_requires=read_requirements(),
    extras_require={
        "dev": [
            "pytest>=7.0.0",
        ],
    },
    entry_points={
        "console_scripts": [
            "heart-disease-ai=heart_disease_ai_platform:main",
            "heart-disease-demo=demo_heart_disease:main",
        ],
    },
    # The four .data files are not packaged. The loader reads them from its
    # data_dir, which defaults to the working directory, so run from a clone.
    keywords=[
        "heart disease",
        "cardiac risk",
        "machine learning",
        "healthcare",
        "SHAP",
        "LIME",
        "explainable AI",
        "risk assessment",
    ],
    project_urls={
        "Bug Reports": "https://github.com/krrishapatel/Heart-Disease-AI-Platform/issues",
        "Source": "https://github.com/krrishapatel/Heart-Disease-AI-Platform",
    },
)
