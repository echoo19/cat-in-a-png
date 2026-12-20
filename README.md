# A cat that recognizes cats

I wanted to see if I could train a neural network to recognize cats and send you the whole thing as a [picture of a cat](cat.png).

<p align="center">
  <a href="cat.png"><img src="docs/reveal.gif" width="384" alt="Nine weights turn into gray pixels. Zooming out from the cat’s eye reveals the whole network."></a>
</p>

Those nine numbers are a filter in the sixth layer (and a tiny part of the cat’s eye). I picked [the picture](training/calibration/target.png) first, then let each of the 36,864 pixels change a little during training.

| Photo | Neural network | Answer |
|:---:|:---:|:---:|
| <img src="examples/dog.jpg" width="94" alt="Dalmatian"> | [<img src="cat.png" width="94" alt="Original weights">](cat.png) | Not a cat |
| <img src="examples/dog.jpg" width="94" alt="Same Dalmatian"> | [<img src="docs/swapped.png" width="94" alt="Output weights swapped">](docs/swapped.png) | Cat |

It got [2,688 of 3,150 test photos](docs/evidence/predictions.csv) right (85.33%). So I [swapped two groups of pixels](swap.py) in the last layer and fixed all 462 mistakes.

It did get the other 2,688 wrong, though.

Try it with your own photo. Download [offline.html](offline.html) and [cat.png](cat.png), turn off Wi-Fi and open the HTML file. Click **Swap output pixels**.

[How it works](docs/methodology.md) · [Training data and code](training/README.md) · [Results](docs/results.md) · [Verify it](docs/proof.md) · [Print it](print.pdf) · [Credits](docs/sources.md)
