# ds_feature_engineering
A python package collating the best preprocessing and feature engineering techniques from Kaggle to improve model development.
It provides both pandas and pyspark implementations of functionality where feasible.

## Purpose of the package
To automate creation and selection of features from datasets for downstream modelling processes.
It provides both the raw functionality and an interface to automatically engineer and select features for modelling.
It supports the most common data science tasks of binary classification and regression.

## Key Assumptions
* The primary user is a data scientist familiar with python and pyspark.
* The downstream models may be of any form, tree-based, parametric or otherwise.
* The package will be published on AWS codeartefact via CI/CD.


## Development
The package is developed with ``uv`` package manager:
* ``uv add`` - to add packages
* ``uv build`` - to build the package


## Examples
Example python scripts using the package are populated in the ``examples/`` folder.


