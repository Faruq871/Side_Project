# Heart and Love Visualization with Matplotlib

A collection of mathematical and artistic visualizations exploring heart-shaped geometries through Python and Matplotlib. This notebook demonstrates how mathematical equations, parametric curves, geometric paths, statistical plotting techniques, and animation can be combined to create different forms of heart and love-themed visualizations. The examples are built using NumPy and Matplotlib, with synthetic data and mathematical functions.

## Topics Covered

| Section | Visualization Techniques |
|---|---|
| 1. Mathematical Foundations | Parametric heart equations |
| 2. Parametric Curves | Classic heart outlines and multiple curves |
| 3. Filled Shapes | Filled hearts and layered color effects |
| 4. Implicit Equations | Mathematical heart boundaries |
| 5. Polar Coordinates | Cardioids and polar curves |
| 6. Bézier Curves | Custom heart geometry using Path |
| 7. Custom Markers | Heart-shaped Matplotlib markers |
| 8. Scatter Plots | Heart-shaped point clouds |
| 9. Heatmaps | Masked heatmap visualization |
| 10. Contour Plots | Heart-shaped contours and density |
| 11. Bar Charts | Love-themed categorical visualization |
| 12. 3D Visualization | 3D heart point clouds |
| 13. 3D Geometry | Extruded heart surfaces |
| 14. Signal Visualization | Synthetic heartbeat signals |
| 15. Figure Composition | Multiple heart visualizations |
| 16. Path Effects | Glowing and layered heart graphics |
| 17. Animation | Beating heart animations |
| 18. Typography | Mathematical symbols and text |
| 19. Creative Combinations | Heart mandalas, particles, and wave patterns |

## Technologies and Libraries

| Library | Purpose |
|---|---|
| NumPy | Mathematical operations and synthetic data generation |
| Matplotlib | Plotting, geometry, rendering, and animation |
| IPython | Displaying interactive notebook animations |
| mpl_toolkits | 3D geometry and visualization utilities |

## Installation

Install the required dependencies:

```bash
pip install numpy matplotlib ipython pillow jupyterlab ipykernel
```

Start JupyterLab:

```bash
jupyter lab
```

Open `Heart and Love.ipynb` and execute the notebook sequentially.

## Animation and Export

Some examples use Matplotlib's `FuncAnimation` to create dynamic visualizations.

GIF export requires Pillow:

```python
animation.save("beating_heart.gif", writer="pillow", fps=25)
```

For MP4 export, FFmpeg must be installed separately.

## Notes

- Mathematical examples use synthetic data and generated coordinates.
- The cardioid and classic parametric heart are different mathematical curves.
- The heartbeat examples are synthetic signal demonstrations, not real ECG recordings or medical diagnostic tools.
- Three-dimensional examples use Matplotlib's built-in 3D plotting capabilities.
- Interactive animations may require additional notebook or rendering configuration.

## License

This project is licensed under the MIT License.
