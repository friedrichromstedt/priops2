#!/bin/bash

py ./suite/main.py

for casestudy in casestudies/*.py
do
    py "$casestudy"
done
