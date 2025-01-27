import nbformat
import json
from nbconvert.preprocessors import ExecutePreprocessor

def run_notebook_cells(notebook_path, cell_indices=None):
    """
    Run specific cells from a Jupyter notebook in the specified order.
    
    Parameters:
    notebook_path (str): Path to the Jupyter notebook file
    cell_indices (list): List of cell indices to execute in order. If None, runs all cells.
    
    Returns:
    dict: Dictionary containing execution results and any outputs
    """
    # Load the notebook
    with open(notebook_path, 'r', encoding='utf-8') as f:
        nb = nbformat.read(f, as_version=4)
    
    # Create an execution processor
    ep = ExecutePreprocessor(timeout=600, kernel_name='python3')
    
    # If no specific cells are specified, run all cells
    if cell_indices is None:
        cell_indices = range(len(nb.cells))
    
    # Validate cell indices
    max_index = len(nb.cells) - 1
    valid_indices = [i for i in cell_indices if 0 <= i <= max_index]
    
    if len(valid_indices) != len(cell_indices):
        print(f"Warning: Some cell indices were out of range. Valid range is 0-{max_index}")
    
    results = {}
    
    # Create a new notebook with only the selected cells
    execution_nb = nbformat.v4.new_notebook()
    execution_nb.metadata = nb.metadata
    
    for idx in valid_indices:
        execution_nb.cells.append(nb.cells[idx])
    
    try:
        # Execute the selected cells
        ep.preprocess(execution_nb)
        
        # Collect results
        for i, cell in enumerate(execution_nb.cells):
            orig_idx = valid_indices[i]
            
            result = {
                'cell_type': cell.cell_type,
                'execution_count': cell.execution_count,
                'success': True
            }
            
            if hasattr(cell, 'outputs'):
                result['outputs'] = [
                    output for output in cell.outputs
                    if output.output_type in ['stream', 'execute_result', 'display_data']
                ]
            
            results[orig_idx] = result
            
    except Exception as e:
        print(f"Error executing cells: {str(e)}")
        results['error'] = str(e)
    
    return results

def save_executed_notebook(notebook_path, results, output_path):
    """
    Save the executed notebook with results to a new file.
    
    Parameters:
    notebook_path (str): Path to the original notebook
    results (dict): Results from run_notebook_cells
    output_path (str): Path where to save the executed notebook
    """
    with open(notebook_path, 'r', encoding='utf-8') as f:
        nb = nbformat.read(f, as_version=4)
    
    # Update cells with execution results
    for idx, result in results.items():
        if isinstance(idx, int):  # Skip 'error' key if present
            cell = nb.cells[idx]
            if result.get('execution_count'):
                cell.execution_count = result['execution_count']
            if result.get('outputs'):
                cell.outputs = result['outputs']
    
    # Save the updated notebook
    with open(output_path, 'w', encoding='utf-8') as f:
        nbformat.write(nb, f)

# Example usage
if __name__ == "__main__":
    notebook_path = r"E:\crop_map\Jupyter\simpler_NN.ipynb"
    cells_to_run = [1, 2, 3, 4]  # Run cells 0, 2, and 4 in that order
    
    # Run specific cells
    results = run_notebook_cells(notebook_path, cells_to_run)
    
    # Print results
    for idx, result in results.items():
        if isinstance(idx, int):
            print(f"\nCell {idx}:")
            print(f"Type: {result['cell_type']}")
            print(f"Execution count: {result['execution_count']}")
            if result.get('outputs'):
                print("Outputs:")
                for output in result['outputs']:
                    if output.output_type == 'stream':
                        print(output.text)
                    elif output.output_type == 'execute_result':
                        print(output.data.get('text/plain', ''))
    
    # Save executed notebook
    save_executed_notebook(notebook_path, results, "executed_notebook.ipynb")