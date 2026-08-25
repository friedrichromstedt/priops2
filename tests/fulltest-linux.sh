#!/bin/bash

python ./suite/main.py

for casestudy in casestudies/*.py
do
    python "$casestudy"
done
