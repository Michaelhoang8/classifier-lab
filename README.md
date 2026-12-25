# Classifier Lab

<img src="docs/screenshots/beans.webp" alt="Two thousand beans in seven coloured piles. As a slider moves, the beans the computer isn't sure about go to a last pile for a person, and the wrong ones nearly vanish" width="100%">

**Two studies of where a computer gets it wrong, and what to do about it. One sorts beans. The other values homes for property tax.**

Download the repo and open either page in a browser. Nothing to install.

## Spill the beans

**Open [`beans/index.html`](beans/index.html).** A computer sorts 2,035 real beans into seven kinds by their shape, and gets 165 wrong. What if it asked a person when it wasn't sure? Move the slider and see.

| It decides alone when it's… | A person sorts | Mistakes left |
|---|---:|---:|
| always | none | 165 |
| at least 70% sure | 11% | 69 |
| **at least 80% sure** | **17%** | **40** |
| at least 90% sure | 26% | 16 |

I picked the 80% line using other beans, then tried it on these. It assumes the person gets theirs right, and you can test that yourself: the page hands you ten beans the computer couldn't decide on.

### The full sorter

![Each kind of bean against what the computer called it. Most mistakes are Dermason and Sira beans swapped for each other](docs/screenshots/sorter.webp)

`python run.py` opens a bigger tool at <http://127.0.0.1:8899> (Python 3.11 or newer, nothing else). Look at any bean, see why the computer chose what it did, find the most similar beans it learned from, or make up your own. You can also train a yes/no sorter on your own CSV.

![Every bean plotted by shape, coloured by kind](docs/screenshots/shapes.webp)

<details>
<summary>How it was tested, and its limits</summary>

- 13,611 beans were measured; 68 exact repeats were left out so the same bean can't be in two groups. 8,124 taught it, 2,031 chose its settings, 1,353 were for adjusting how sure it says it is, and 2,035 were kept for the test.

| | Right | Macro F1 | Log loss (lower is better) |
|---|---:|---:|---:|
| Always guess the commonest kind | 26.1% | 0.059 | 1.834 |
| **The sorter** (logistic regression) | **91.9%** | **0.932** | **0.212** |
| A random forest, to compare | 91.8% | 0.928 | 0.260 |

- Adjusting its sureness made it very slightly worse on new beans, and the page says so.
- The data doesn't say which farm or camera each bean came from, so beans from somewhere new could be harder. [More on the method](docs/METHOD.md).
</details>

## Who pays too much property tax?

<p align="center"><img src="docs/screenshots/homevalue.webp" alt="A night map of King County homes. Under one flat rate the south glows red and Seattle glows blue. With comparable sales most lights turn yellow" width="100%"></p>

Property tax is split by what each home is said to be worth. Get the values wrong and some people pay for others. **Download the repo and open [`homevalue/index.html`](homevalue/index.html) in a browser.** Nothing to install. Every light is a real home that sold in King County, Washington, and clicking one shows its tax and the sales it was compared with.

| How homes are valued | Typical miss (15 or less is good) | Tilt against cheap homes (0.98 to 1.03 is fair) |
|---|---|---|
| One price per square foot | 34.4 | 1.152 |
| A formula | 13.7 | 1.037 |
| **Comparable sales** | **12.6** | **1.025** |

With one flat rate, the cheapest tenth of homes is valued 19% too high and the dearest tenth 25% too low. Only comparable sales pass both tests.

<details>
<summary>How it works, and its limits</summary>

- 16,860 sales up to February 2015 set the values. 4,752 later sales test them, the way an assessor has to work.
- The formula is a regression on size, quality, age, view, area and date. The comparable method takes the 12 most similar sales nearby and adjusts each one for how it differs, as an appraiser's grid does.
- The two tests are the coefficient of dispersion and the price-related differential, which assessors' offices report. The tests also check both on examples worked by hand.
- `python -m homevalue.build` repeats the study in seconds with NumPy.
- These are this project's values, not the county's own assessments. Sales data: "House Sales in King County, USA", May 2014 to May 2015, public domain (CC0).
</details>

## Checking it

- 44 Python tests and 11 JavaScript tests, on Linux and Windows.
- `scripts/verify_study.py` works the whole bean study out again with SciPy and scikit-learn, sharing none of this project's code. CI also retrains it from scratch and compares.
- A browser plays the bean page at computer and phone size, and clicks through the full sorter.

```sh
python -m unittest discover -s tests
node --test
pip install -r requirements-training.txt && python scripts/verify_study.py
```

## Licences

Code: [MIT](LICENSE). Beans: Murat Koklu and Ilker Ali Ozkan, [Dry Bean Dataset](https://doi.org/10.24432/C50S4B), UCI, [CC BY 4.0](dataset/raw/CC-BY-4.0.txt). Homes: public domain (CC0). Lettering: Corben and Onest, SIL Open Font License (in `beans/fonts`).
