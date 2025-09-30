# MLTools Library Information

## Project Type
This is a **Python library/package**, not an application or web service.

## What This Means
- **No server to run**: Libraries are imported by other Python programs
- **No workflow needed**: This is code that others use in their projects
- **Usage**: Install via `pip install -e .` and import in your Python scripts

## How to Use
```python
from mltools import DataProcessor, Classifier, ModelEvaluator

# Use the library in your code
processor = DataProcessor('data.csv')
classifier = Classifier()
# ... and so on
```

## Examples
See the `examples/` directory for complete usage demonstrations:
- `classification_example.py` - Binary/multiclass classification
- `clustering_example.py` - Unsupervised clustering
- `full_pipeline_example.py` - Complete ML workflow

## Testing
Run `python test_mltools.py` to verify all components work correctly.
