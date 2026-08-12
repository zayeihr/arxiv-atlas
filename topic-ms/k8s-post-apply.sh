#!/bin/bash

rm -f ./deployment*.yml

# Check if deletion was successful
if [ $? -eq 0 ]; then
    echo "Files matching pattern deployment*.yml succesfully deleted."
else
    echo "An error occurred while deleting files"
fi
