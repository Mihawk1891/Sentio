from setuptools import setup, find_packages

setup(
    name='svaraaiproject',
    version='0.1',
    packages=find_packages(),
    install_requires=[
        'pandas',
        'numpy',
        'scikit-learn',
        'joblib',
        'transformers',
        'torch',
        'spacy',
        'datasets',
        'evaluate',
    ],
)
