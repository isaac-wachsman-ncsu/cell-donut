"""Execute the example's ordinary Python cells without a socket-based kernel.

Useful in environments that disallow Jupyter's TCP and Unix sockets. Only the
example's Matplotlib inline magic is skipped; Python cells share one namespace.
Figures and streams are embedded in the notebook, and exceptions stop execution.
Normal Jupyter execution remains the intended interactive user workflow.
"""

import argparse
import base64
import contextlib
import io
from pathlib import Path

import matplotlib
import nbformat

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("notebook", nargs="?", default="examples/01_pipeline.ipynb")
    path = Path(parser.parse_args().notebook)
    notebook = nbformat.read(path, as_version=4)
    namespace = {"__name__": "__main__"}
    execution = 0
    for index, cell in enumerate(notebook.cells):
        if cell.cell_type != "code":
            continue
        execution += 1
        outputs = []

        def show(*args, **kwargs):
            for number in plt.get_fignums():
                figure = plt.figure(number)
                buffer = io.BytesIO()
                figure.savefig(buffer, format="png", dpi=110, bbox_inches="tight")
                outputs.append(
                    nbformat.v4.new_output(
                        "display_data",
                        data={
                            "image/png": base64.b64encode(buffer.getvalue()).decode(
                                "ascii"
                            ),
                            "text/plain": repr(figure),
                        },
                        metadata={},
                    )
                )
            plt.close("all")

        plt.show = show
        source = "\n".join(
            line
            for line in cell.source.splitlines()
            if line.strip() != "%matplotlib inline"
        )
        stream = io.StringIO()
        with contextlib.redirect_stdout(stream), contextlib.redirect_stderr(stream):
            exec(compile(source, f"{path}:cell_{index}", "exec"), namespace)
        cell.execution_count = execution
        if stream.getvalue():
            outputs.append(
                nbformat.v4.new_output("stream", name="stdout", text=stream.getvalue())
            )
        cell.outputs = outputs
        print(f"Executed cell {index}: {len(outputs)} output(s)", flush=True)
    notebook.metadata["execution_note"] = (
        "Python code cells executed in process; socket-based Jupyter kernels are restricted in the validation environment."
    )
    nbformat.validate(notebook)
    nbformat.write(notebook, path)
    print(f"Executed {execution} code cells; saved {path}")


if __name__ == "__main__":
    main()
