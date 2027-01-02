"""The console guide: rules and every command of both console modes.

One source for the console's ? panel, the ``Commands`` listing and the
manual page ``docs/console_guide.rst`` (regenerate it with
``python -m pyathina.console_help > docs/console_guide.rst``; a test checks
it is current and that every command has an entry).
"""

from __future__ import annotations

import html as _html
import re
from dataclasses import dataclass

from pyathina import folder_commands

MODES = ("python", "igor")
TITLES = {"python": "Python", "igor": "Igor Pro emulation"}


@dataclass(frozen=True)
class Entry:
    """One command: what you type, its syntax and what it does."""

    name: str
    syntax: str
    text: str
    insert: str = ""  # put on the command line (default: name + " " or "(")

    def template(self, mode: str) -> str:
        if self.insert:
            return self.insert
        if mode == "python" or self.syntax.startswith(self.name + "("):
            return self.name + "("
        return self.name + " "


@dataclass(frozen=True)
class Rule:
    """An example and what it shows."""

    code: str
    text: str


@dataclass(frozen=True)
class Section:
    title: str
    intro: str = ""
    rules: tuple = ()
    entries: tuple = ()
    runnable: bool = False  # its examples can be put on the command line


# ------------------------------------------------------------- Igor Pro


_IGOR_RULES = (
    Section(
        "Quick start",
        "Igor Pro's command line: commands separated by ; or on lines of their own, "
        "// starts a comment. Names ignore case. Undo reverts a command line. "
        "Tab completes a name, and again goes through the suggestions.",
        rules=(
            Rule("Make/O/N=(100,100) img = x + 10*y", "a new wave; the right side runs for every point"),
            Rule("img[0][] = q", "row 0, every column: p q r are the point's row, column, layer"),
            Rule("img = stack[p][q][10]", "layer 10 of a stack"),
            Rule("Duplicate/O cp, xmcd; xmcd = (cp - cm)/(cp + cm)", "two commands on one line"),
            Rule("Print mean(img), WaveMax(img)", "results print below the command"),
            Rule("ImageStats/BEAM/R=roi stack", "average spectrum inside an ROI → W_ISBeamAvg"),
            Rule("Undo", "revert the last command line (athina)"),
        ),
        runnable=True,
    ),
    Section(
        "Dimensions and points",
        "Rows are athina's x axis, columns its y axis, layers its z axis "
        "(often energy) and chunks the t axis of 4D data (often time). A "
        "single image is 2D, a profile 1D.",
        rules=(
            Rule("w[row][column][layer][chunk]", "point numbers, from 0"),
            Rule("w(x)(y)(z)(t)", "scaled values (SetScale); 1D waves interpolate, others take the nearest point"),
            Rule("p  q  r  s", "wave assignment: row, column, layer and chunk of the point being set"),
            Rule("x  y  z  t", "wave assignment: the same in scaled units of the destination"),
            Rule("dest = w", "wave assignment: a wave on the right gives its value at the same p, q, r, s"),
            Rule("Make/N=(256,256,40,12) ts", "a 4D wave: 12 chunks of 40 layers (one chunk is a 3D wave)"),
        ),
    ),
    Section(
        "Subranges (left side)",
        rules=(
            Rule("w[10,20] = 0", "points 10 to 20"),
            Rule("w[0,98;2] = 1", "every second point"),
            Rule("w[51,*] = 27", "to the last point (* or INF)"),
            Rule("w[][3] = 0", "[] is a whole dimension: column 3"),
            Rule("w(1.5,2.5) = 0", "X from 1.5 to 2.5"),
            Rule("w = {1,2,3}", "values (and size) from a list; {{…},{…}} gives columns"),
            Rule("w[indexWave] = 0", "the points listed in another wave"),
        ),
        runnable=True,
    ),
    Section(
        "Operators",
        "From highest to lowest precedence. Comparisons give 1 or 0.",
        rules=(
            Rule("^  <<  >>", "power and bit shifts (2^3^2 is 64)"),
            Rule("-  !  ~", "negation, logical not, bitwise not (-2^2 is -4)"),
            Rule("*  /", "multiplication, division"),
            Rule("+  -", "addition (also joins text), subtraction"),
            Rule("==  !=  <  >  <=  >=  &  |  %^", "comparisons, bitwise and, or, xor"),
            Rule("&&  ||  a ? b : c", "logic and condition, left to right; ':' needs spaces"),
            Rule("+=  -=  *=  /=", "change the destination"),
        ),
    ),
    Section(
        "Names, text and variables",
        rules=(
            Rule("'source [bin]'", "a name with spaces or other characters (or its alias source_bin)"),
            Rule("root:'Run 1':w   :sub:w   ::w", "waves in other data folders (:: is the parent)"),
            Rule("$str   $(\"w\" + num2str(3))", "a string used as a name"),
            Rule('"text"', "text; \\r \\t \\\" escapes and U+2022 characters"),
            Rule("s[0,4]", "characters 0 to 4 of a string; s[0,4] = \"hi\" replaces them"),
            Rule('Variable v = 1; String s = "a"', "console variables (x and p can be variables too)"),
        ),
    ),
)

_IGOR_OPERATIONS = (
    Section(
        "Operations: waves",
        "Flags follow the name: Make/O/N=(10,20). Expressions in flags need "
        "parentheses: /N=(2*n).",
        entries=(
            Entry("Make", "Make [/O /N=n or (rows,cols,layers,chunks) /D /I /W /B /U /C] name [= expr or {list}], …",
                  "new waves (single precision, 128 points by default); /O overwrites; /C complex "
                  "(with /S or /D)", "Make/O/N=100 "),
            Entry("Duplicate", "Duplicate [/O /R=[p1,p2][q1,q2]… or (x1,x2)…] src, dest, …",
                  "copy a wave or part of it; [][1] is column 1, [][1,*] all from there on", "Duplicate/O "),
            Entry("Redimension", "Redimension [/N=n or (rows,cols,layers,chunks) /D /S /I /W /B /U /C /R /E=1] wave, …",
                  "new size or number type, keeping the data; /N=-1 keeps a size; /C complex, "
                  "/R real (drops the imaginary part); /E=1 reshapes"),
            Entry("SetScale", 'SetScale [/P /I] x|y|z|t|d, start, delta or end [, "units"], wave, …',
                  "scaling and units of a dimension (/P start and delta, /I start and end; d: data units)",
                  "SetScale/P x "),
            Entry("CopyScales", "CopyScales [/P /I] src, wave, …", "copy scaling and units"),
            Entry("KillWaves", "KillWaves [/A /Z] wave, …", "remove waves (/A all in the data folder)"),
            Entry("Rename", "Rename old, new", "rename a wave or variable"),
            Entry("MoveWave", "MoveWave wave, folder:[newName]", "move a wave to another data folder"),
            Entry("InsertPoints", "InsertPoints [/M=dim /V=value] before, count, wave, …",
                  "insert rows (/M=1 columns, /M=2 layers, /M=3 chunks)"),
            Entry("DeletePoints", "DeletePoints [/M=dim] start, count, wave, …",
                  "delete rows (/M=1 columns, /M=2 layers, /M=3 chunks)"),
            Entry("Concatenate", 'Concatenate [/O /NP[=dim] /KILL] {w1, w2, …} or "w1;w2;", dest',
                  "join waves; waves of one size become a new dimension unless /NP "
                  "(3D waves become the chunks of a 4D wave); images and the "
                  "layers of 3D and 4D waves keep their z values (photon energies) when all have "
                  "the same unit; else z goes on with the step of the first wave", "Concatenate/O {"),
            Entry("SplitWave", 'SplitWave [/N=base or /NAME="a;b;" /SDIM=n /SCL=1 /DDF=folder /O /NOTE] wave',
                  "new waves of the columns of a 2D wave, the layers of a 3D one or the chunks "
                  "of a 4D one (/SDIM: their dimensions); /SCL=1 copies the scaling, and an image "
                  "gets the z value of its layer; S_waveNames lists them", "SplitWave/N="),
            Entry("Note", 'Note [/K /NOCR] wave [, "text"]', "add to the wave note (the dataset note); /K clears it; "
                  "a data folder path ending in : (root:a:, :) adds to the folder's note"),
        ),
    ),
    Section(
        "Operations: analysis",
        "Results go into V_ variables (V_avg, V_LevelX …) and Igor's output "
        "waves (W_Histogram, W_FindLevels …) in the current data folder.",
        entries=(
            Entry("WaveStats", "WaveStats [/Q /M=1 /R=[p1,p2] or (x1,x2) /RMD=[…][…] /P /W /ALPH=a /C=method] wave",
                  "V_npnts, V_avg, V_sdev, V_rms, V_min, V_max, their locations …; "
                  "/W also M_WaveStats (Igor's 33 rows, with the confidence interval of the mean); "
                  "complex waves: the real part, or /C=1 real, 2 imaginary, 4 magnitude, 8 phase "
                  "(added up: a column of M_WaveStats each)"),
            Entry("Smooth", "Smooth [/B[=passes] /M=threshold /MPCT=n /S=2|4 /E=end /DIM=dim] num, wave, …",
                  "binomial (num passes), boxcar /B, running median /M or Savitzky-Golay /S; "
                  "the whole wave as 1D unless /DIM"),
            Entry("Differentiate", "Differentiate [/DIM=d /METH=0|1|2 /EP=1 /P] wave [/X=xw] [/D=dest], …",
                  "derivative along rows (central, forward or backward differences); NaN where X stays the same or turns back"),
            Entry("Integrate", "Integrate [/DIM=d /METH=0|1|2 /T /P] wave [/X=xw] [/D=dest], …",
                  "running integral (rectangles, /T trapezoids)"),
            Entry("Sort", "Sort [/R] key or {key1, key2}, wave, …", "sort waves by the key's values"),
            Entry("MakeIndex", "MakeIndex [/R] key or {key1, key2}, indexWave", "the order that sorts the key"),
            Entry("IndexSort", "IndexSort indexWave, wave, …", "reorder waves with an index wave"),
            Entry("Reverse", "Reverse [/DIM=d /P] wave [/D=dest], …",
                  "reverse the points (the scaling follows the values unless /P)"),
            Entry("Rotate", "Rotate points, wave, …", "shift the values, wrapping around"),
            Entry("Unwrap", "Unwrap modulus, wave, …",
                  "undo wave = mod(wave, modulus) in 1D waves (Unwrap 2*pi, phase)", "Unwrap 2*pi, "),
            Entry("Extract", "Extract [/O /INDX] src, dest, condition",
                  "values (/INDX point numbers) where the condition is true", "Extract/O "),
            Entry("Interpolate2", "Interpolate2 [/T=1|2 /N=points /E=1|2 /I=3 /X=xDest /Y=yDest] [xWave,] yWave",
                  "straight lines (/T=1) or a cubic spline (/T=2) through y over x, at /N even steps (200) or, with "
                  "/I=3, at the x of the destination → yWave_L or yWave_CS", "Interpolate2/T=1/N=200 "),
            Entry("Histogram", "Histogram [/B={start,width,n} or /B=1…5 /C /CUM /P /A /DEST=d] src [, dest]",
                  "histogram into dest or W_Histogram; /A adds to the counts that are there, in the same bins "
                  "(other bins are refused); /C and /P: X are the centres of the bins, which athina "
                  "remembers for the next /A", "Histogram/B={"),
            Entry("FindLevel", "FindLevel [/B=box /EDGE=1|2 /P /Q /R=(x1,x2) /T=dx] wave, level",
                  "first crossing → V_LevelX (/R=(x2,x1) searches backwards)"),
            Entry("FindLevels", "FindLevels [/B=box /D=dest /EDGE=1|2 /M=minWidthX /N=max /P /Q /R=(x1,x2)] wave, level",
                  "every crossing → W_FindLevels"),
            Entry("FindPeak", "FindPeak [/B=box /I /M=min /N /P /Q /R=(x1,x2)] wave",
                  "the first peak → V_PeakLoc, V_PeakVal, V_PeakWidth (/N a minimum)"),
            Entry("FFT", "FFT [/OUT=1…7 /MAG /MAGS /REAL /DEST=d /PAD={n,…} /RP=[a,b] /RX=(x1,x2) "
                  "/WINF=Hanning /ROWS /COLS /Z] wave",
                  "Igor's transform, Σ f[k] exp(+2πi kn/N): complex (a real wave keeps the N/2+1 "
                  "non-negative frequencies of its rows; other dimensions and complex waves are "
                  "centred on zero unless /Z), or /OUT=2 real part, 3 magnitude, 4 its square, "
                  "5 phase, 6 and 7 scaled (√2 and 2 but at zero and Nyquist frequency); "
                  "no flags: the wave itself, else W_FFT or M_FFT", "FFT/DEST="),
            Entry("IFFT", "IFFT [/C /R /Z /DEST=d /ROWS /COLS] wave",
                  "the inverse, (1/N) Σ F[n] exp(−2πi kn/N): real values of 2·(N−1) points, or "
                  "complex for a 1D wave of 2^n points (/R real) or with /C, centred dimensions "
                  "rotated back unless /Z; x from 0, units back (Hz → s, 1/m → m)",
                  "IFFT/DEST="),
        ),
    ),
    Section(
        "Operations: images and stacks",
        entries=(
            Entry("ImageStats", "ImageStats [/P=layer /C=chunk /R=roiWave /G={p0,p1,q0,q1} /BEAM /M=1] image",
                  "statistics of a layer, without NaN and infinity → V_avg …; "
                  "/BEAM: average, min, max of every layer in the ROI "
                  "→ W_ISBeamAvg, W_ISBeamMin, W_ISBeamMax (ROI pixels are 0); 4D waves: of one chunk, "
                  "the first without /C"),
            Entry("ImageTransform", "ImageTransform [/P=layer /G=n /BEAM={row,col} /CHIX=chunk /D=wave /METH=m /O] keyword image",
                  "getPlane, getBeam, getRow, getCol, sumPlane, sumPlanes, averageImage, x/y/zProjection, "
                  "sumAllRows, sumAllCols, flipRows, flipCols, flipPlanes, removeZplane, transposeVol; "
                  "4D waves: getChunk (→ M_Chunk), setChunk and insertChunk (/D=3D wave); "
                  "flipRows and flipCols turn every layer, or with /P one layer of a 3D wave"),
            Entry("MatrixFilter", "MatrixFilter [/N=n /P=passes] filter image",
                  "n×n avg, gauss, median, min, max, sharpen, sharpenmore, point, FindEdges or NaNZapMedian "
                  "on every layer, n from 3 to 333 (odd for gauss); NaNZapMedian fills NaNs with the median "
                  "around them, again and again until none is left unless /P", "MatrixFilter/N=3 gauss "),
            Entry("ImageFilter", "ImageFilter [/N=n /P=passes] filter image", "the same as MatrixFilter",
                  "ImageFilter/N=3 gauss "),
            Entry("MatrixTranspose", "MatrixTranspose [/DEST=d] matrix", "swap rows and columns"),
            Entry("MatrixOp", "MatrixOp [/O /KCLS /P=1|2 /S] dest = expression",
                  "matrix expressions, layer by layer: a x b (matrix product), a . b (dot product), "
                  "a^t and a^h (transposes) and MatrixOp's functions (below); a complex expression "
                  "makes a complex wave; an M×1 result is 1D "
                  "unless /KCLS, /P=1 prints it, /P=2 only prints it, /S keeps dest's scaling",
                  "MatrixOp/O "),
            Entry("FastOp", "FastOp dest = expression", "the same as the assignment"),
            Entry("MultiThread", "MultiThread dest = expression", "the same as the assignment"),
        ),
    ),
    Section(
        "Operations: text and variables",
        entries=(
            Entry("Print", "Print [/D] expr, …", "print numbers, text and waves (/D: 15 digits)"),
            Entry("printf", 'printf "format", value, …',
                  "formatted output: %g %d %f %e %s %x %b %c and %W0P prefixes; \\r ends the line",
                  'printf "'),
            Entry("sprintf", 'sprintf strVar, "format", value, …', "formatted text into a string variable"),
            Entry("Variable", "Variable [/C] name [= expr], …", "numeric variables (/C complex)"),
            Entry("String", 'String name [= "text"], …', "string variables"),
            Entry("KillVariables", "KillVariables [/A /Z] name, …", "remove numeric variables"),
            Entry("KillStrings", "KillStrings [/A /Z] name, …", "remove string variables"),
            Entry("SplitString", "SplitString /E=regex str, s1, s2, …",
                  "groups of a regular expression into string variables", 'SplitString/E="'),
            Entry("Execute", 'Execute [/Z] "command line"', "run a command line given as text", 'Execute "'),
            Entry("SetRandomSeed", "SetRandomSeed seed", "the same seed gives the same noise again (enoise, gnoise, …)"),
        ),
    ),
    Section(
        "Operations: data folders",
        entries=(
            Entry("SetDataFolder", "SetDataFolder path", "change the current data folder (root:a:b, :sub, ::)"),
            Entry("cd", "cd path", "the same as SetDataFolder (also cd ..)"),
            Entry("NewDataFolder", "NewDataFolder [/O /S] path", "a new data folder (/S makes it current)"),
            Entry("KillDataFolder", "KillDataFolder [/Z] path", "remove a data folder and everything in it",
                  "KillDataFolder folderName"),
            Entry("pwd", "pwd", "print the current data folder"),
            Entry("Dir", "Dir [path]", "list the folders, waves, variables and strings"),
        ),
    ),
    Section(
        "Operations: windows and others",
        entries=(
            Entry("Display", "Display wave, … [vs xWave]", "open a viewer for each wave; with vs xWave each one over the "
                  "values of xWave, as a new wave y_vs_x ('as' is ignored)"),
            Entry("NewImage", "NewImage image", "open a viewer"),
            Entry("AppendToGraph", "AppendToGraph wave, …", "open a viewer for each wave"),
            Entry("AppendImage", "AppendImage image", "open a viewer"),
            Entry("Edit", "Edit wave, …", "open Edit data (a table of values)"),
            Entry("ModifyImage", "ModifyImage image, imCmplxMode=m",
                  "what the image windows of a complex wave show: 0 magnitude, 1 real, 2 imaginary, "
                  "3 phase (radians); athina takes imCmplxMode only", "ModifyImage "),
            Entry("ModifyGraph", "ModifyGraph noLabel[(axis)]=n",
                  "what is written at an axis of the graph or image in front (bottom, left, top), or at all of its "
                  "axes: 0 numbers and title, 1 the title only, 2 nothing; of Igor's other graph settings athina "
                  "has cmplxMode", "ModifyGraph noLabel="),
            Entry("ModifyGraph", "ModifyGraph cmplxMode[(wave)]=c",
                  "what curve windows show of complex values: 0 real and imaginary (dashed), 1 real, "
                  "2 imaginary, 3 magnitude, 4 phase (radians); without a wave the front curve "
                  "window", "ModifyGraph cmplxMode="),
            Entry("Abort", 'Abort ["message"]', "stop the command line with a message"),
            Entry("DoAlert", 'DoAlert type, "message"', "print the message"),
            Entry("Silent", "Silent num", "accepted, no effect"),
            Entry("PauseUpdate", "PauseUpdate", "accepted, no effect"),
            Entry("ResumeUpdate", "ResumeUpdate", "accepted, no effect"),
            Entry("DoUpdate", "DoUpdate", "accepted, no effect"),
            Entry("Beep", "Beep", "accepted, no effect"),
            Entry("Sleep", "Sleep time", "accepted, does not wait"),
            Entry("WAVE", "WAVE w = path", "accepted, no effect on the command line (as in Igor)"),
            Entry("NVAR", "NVAR v = path", "accepted, no effect on the command line"),
            Entry("SVAR", "SVAR s = path", "accepted, no effect on the command line"),
            Entry("DFREF", "DFREF d = path", "accepted, no effect on the command line"),
        ),
    ),
    Section(
        "athina operations",
        "Command syntax changes the wave; call syntax makes a new one: "
        "Bin w1, 2 or w2 = Bin(w1, 2).",
        entries=(
            Entry("Undo", "Undo", "revert the last command line (up to 10)"),
            Entry("ls", "ls", "waves and folders here, with sizes and aliases"),
            Entry("Commands", "Commands", "print every command with what it takes"),
            Entry("Bin", "Bin wave, x [, y, z]", "bin by integer factors (y defaults to x)"),
            Entry("Crop", "Crop wave, x, y, width, height", "keep a rectangle (pixels)"),
            Entry("Average", "Average wave", "the mean of all layers that have values"),
            Entry("SelectLayers", "SelectLayers wave, 0, 2, 5", "keep these layers (from 0)"),
            Entry("RemoveLayers", "RemoveLayers wave, 0, 2", "remove these layers (from 0)"),
            Entry("RotateAxes", 'RotateAxes wave, "XZY"', "swap axes, as Image > Geometry > Rotate Axes"),
            Entry("Edges", 'Edges wave [, "sobel"|"scharr"|"laplacian"|"canny", size]', "edge detection"),
        ),
    ),
)

# Built-in functions by group; the syntax and text come from igor_functions.
_IGOR_FUNCTION_GROUPS = (
    ("Functions: math", "abs sign sqrt exp ln log alog sin cos tan asin acos atan atan2 sinh cosh tanh "
     "asinh acosh atanh floor ceil round trunc mod min max limit numtype sinc sawtooth erf erfc gauss "
     "gamma gammln factorial binomial poly"),
    ("Functions: constants and time", "Pi e NaN Inf DateTime ticks date time Secs2Date Secs2Time date2secs IgorVersion"),
    ("Functions: complex numbers", "cmplx real imag conj cabs magsqr"),
    ("Functions: noise", "gnoise enoise poissonNoise expNoise binomialNoise"),
    ("Functions: wave properties", "numpnts WaveDims DimSize DimOffset DimDelta leftx rightx deltax pnt2x "
     "x2pnt ScaleToIndex IndexToScale WaveUnits WaveType NameOfWave WaveExists note"),
    ("Functions: wave statistics", "sum mean median Variance WaveMax WaveMin area faverage norm"),
    ("Functions: interpolation and search", "interp Interp2D Interp3D BinarySearch BinarySearchInterp"),
    ("Functions: text", "num2str num2istr str2num strlen strsearch ReplaceString UpperStr LowerStr "
     "TrimString RemoveEnding PadString char2num num2char CmpStr StringMatch GrepString SelectString SelectNumber"),
    ("Functions: lists and keys", "ItemsInList StringFromList AddListItem RemoveFromList RemoveListItem "
     "WhichListItem FindListItem "
     "ListMatch SortList StringByKey NumberByKey"),
    ("Functions: objects and folders", "WaveList VariableList StringList exists GetDataFolder "
     "DataFolderExists DataFolderDir CountObjects"),
)

_FUNCTION_NOTES = {
    "Functions: wave statistics": "Optional X range: mean(w, x1, x2). Images and stacks count as 1D, "
    "rows varying fastest.",
    "Functions: noise": "A new value for every point of a wave assignment; SetRandomSeed repeats them.",
}


_MATRIXOP_GROUPS = (
    ("MatrixOp: matrices", "inv det Trace chol expm identity const zeroMat outerProduct kronProd getDiag "
     "diagonal diagRC triDiag backwardSub forwardSub productDiagonal Frobenius oneNorm normP covariance"),
    ("MatrixOp: each layer", "sum mean maxVal minVal sumSqr sumND numPoints numRows numCols"),
    ("MatrixOp: rows and columns", "sumCols sumRows averageCols varCols productCols productRows maxCols "
     "minCols maxRows minRows normalize normalizeCols normalizeRows subtractMean subtractMin scaleCols "
     "scaleRows catCols catRows rowRepeat colRepeat redimension subRange rotateRows rotateCols removeCol "
     "row col intMatrix transposeVol"),
    ("MatrixOp: layers, chunks and beams", "layer chunk layerStack beam sumBeams"),
    ("MatrixOp: point by point", "sq rec powR powC sgn mag magSqr phase cbrt log2 hypot maxAB minAB equal "
     "greater greaterOrEqual not replaceNaNs setNaNs replace clip within scale zapNaNs zapZeros"),
)

_MATRIXOP_NOTE = (
    "Inside MatrixOp only. A 1D wave is a column; 3D and 4D waves go layer by layer. Operators of the "
    "same precedence group from left to right, as in arithmetic: a - b - c is (a - b) - c and a / b / c "
    "is (a / b) / c. The console's other functions (abs, sqrt, exp, sin, …) work point by point."
)


def _matrixop_sections() -> tuple:
    from pyathina.igor_matrixop import functions

    table = functions()
    sections = []
    for number, (title, names) in enumerate(_MATRIXOP_GROUPS):
        entries = []
        for name in names.split():
            function = table[name.casefold()]
            syntax, _, text = function.doc.partition(": ")
            entries.append(Entry(function.name, syntax, text, function.name + "("))
        sections.append(Section(title, _MATRIXOP_NOTE if number == 0 else "", entries=tuple(entries)))
    return tuple(sections)


def _function_sections() -> tuple:
    from pyathina.igor_functions import FUNCTIONS

    sections = []
    for title, names in _IGOR_FUNCTION_GROUPS:
        entries = []
        for name in names.split():
            function = FUNCTIONS[name.casefold()]
            syntax, _, text = function.doc.partition(": ")
            insert = function.name if function.params == "" else function.name + "("
            entries.append(Entry(function.name, syntax, text, insert))
        sections.append(Section(title, _FUNCTION_NOTES.get(title, ""), entries=tuple(entries)))
    return tuple(sections)


_IGOR_EXTRAS = (
    Section(
        "athina additions",
        rules=(
            Rule("new = cp - cm", "a new name makes a wave (Igor would need Make or Duplicate first)"),
            Rule("layer5 = stack[][][5]", "part of a wave as a new wave"),
            Rule("Print w1.xr, np.mean(w1)", "Python attributes and numpy work in expressions"),
            Rule('W("root:other:name")', "any wave by name or path"),
        ),
    ),
    Section(
        "Not available",
        "Text waves, := dependencies, user "
        "functions, macros and flow control (procedures only in Igor), graph and "
        "layout commands (ModifyGraph and ModifyImage take only the complex display "
        "modes, and ModifyGraph noLabel), CurveFit, Resample and Convolve.",
    ),
)


# --------------------------------------------------------------- Python


_PYTHON_SECTIONS = (
    Section(
        "Quick start",
        "Real Python. Datasets in the current data folder are variables; "
        "assigning to them changes the experiment. # starts a comment. Tab "
        "completes a name, and again goes through the suggestions.",
        rules=(
            Rule("xmcd = (cp - cm) / (cp + cm)", "a new wave from waves in the current folder"),
            Rule("w1 *= 2", "changes w1 (Undo() reverts)"),
            Rule("w1[0] = 0", "numpy indexing: w1[layer, row, column] (row is y); 4D: w[chunk, layer, row, column]"),
            Rule("w2 = Smooth(w1, 5)", "commands return a new wave"),
            Rule("W('source [bin]')", "a name that is not Python (or its alias source_bin)"),
            Rule("_tmp = w1 * 0", "names starting with _ are not stored"),
        ),
        runnable=True,
    ),
    Section(
        "Data folders, as in a shell",
        "On the experiment: names or paths (raw, .., raw/w1, root:raw), a name with "
        "a space in quotes, * for many. Undo() takes back what they change. A line "
        "that is Python stays Python: cp - cm. For the disk, in IPython, ! goes in "
        "front: !ls, !mkdir raw; to go to a folder there: %cd ~/data.",
        entries=tuple(
            Entry(name, syntax, text[:1].lower() + text[1:].partition(" On the disk:")[0].rstrip("."), insert=f"{name} ")
            for name, (syntax, text) in folder_commands.COMMANDS.items()
        ),
    ),
    Section(
        "IPython",
        "Where IPython is installed (pip install \"pyathina[ipython]\"). ! and % "
        "are about the disk. A command that deletes files there asks first.",
        rules=(
            Rule("!mkdir results", "a command of the shell"),
            Rule("files = !ls *.h5", "what it prints, as a list"),
            Rule("%cd ~/data", "the folder on the disk that ! and open() work in"),
            Rule("%run -i script.py", "a script: its arrays become datasets (-i: it knows yours by name)"),
            Rule("%timeit np.sin(w1)", "how long a line takes"),
            Rule("Smooth?", "what it is"),
        ),
        runnable=True,
    ),
    Section(
        "Wave commands",
        "Each returns a new wave; assign it to keep it: w2 = Bin(w1, 2). "
        "On 4D waves they work on every chunk.",
        entries=(
            Entry("Smooth", 'Smooth(w, size=3, method="gaussian", passes=1, sigma=1.0)',
                  'image smoothing: "gaussian" (Igor\'s MatrixFilter gauss), "average", "median", '
                  '"bilateral" or "unsharp"; sigma is the width of the last two'),
            Entry("Bin", "Bin(w, x=2, y=x, z=1)", "bin by integer factors"),
            Entry("Crop", "Crop(w, x, y, width, height)", "keep a rectangle (pixels)"),
            Entry("Resample", 'Resample(w, z, y, x, method="linear")', "resample to a new shape"),
            Entry("Average", "Average(w)", "the mean of all layers that have values"),
            Entry("Reverse", "Reverse(w)", "reverse the layer order"),
            Entry("SelectLayers", "SelectLayers(w, 0, 2, 5)", "keep these layers (from 0)"),
            Entry("RemoveLayers", "RemoveLayers(w, 0, 2)", "remove these layers (from 0)"),
            Entry("RotateAxes", 'RotateAxes(w, "XZY")', "swap axes, as Image > Geometry > Rotate Axes"),
            Entry("Edges", 'Edges(w, method="sobel", size=3)', 'edge detection: "sobel", "scharr", "laplacian", "canny"'),
        ),
    ),
    Section(
        "From a file to a result",
        "Each does what its button does. In one line: "
        "avg = Average(Drift(Load(file))), which keeps only the average; or in a "
        "function of your own, with a window for its arguments: Window > Scripts > My Macros.",
        entries=(
            Entry("Load", 'Load("run/w034.tif"), Load("run/*-0042-*.dat"), Load("run")',
                  "the image, stack or spectrum in a file; several files, or a folder of .dat files or STXM scans, as one stack. "
                  "Of a file that holds several: Load(file, \"name\"), or by number, 0 is the first. On Windows write C:/data/w034.tif or r\"C:\\data\\w034.tif\""),
            Entry("LoadTable", 'LoadTable("run/loop.csv", x="field", y=["signal"]), LoadTable(file, 0, [1, 3], names=3, first=5)',
                  "columns of a text file (CSV, tabs …) or a JSON file as curves over the column x, as File > Import > Table… "
                  "does; x and y by number, from 0, or by name. For separator, decimal, names, first, table and as_image see "
                  "the manual, Scripting"),
            Entry("Scale", 'Scale(w, z=(635, 660), units={"z": "eV"}, labels=None)',
                  "the values of the axes z, y and x, from the first layer, row or column to the last, as Change Scaling; units={\"d\": \"counts\"} is the unit of the values"),
            Entry("Drift", 'Drift(w, method="Correlation", reference=0, region=None, largest=None, whole_pixels=False, step_by_step=False)',
                  'drift correction as Auto Drift: "Correlation", "Phase", "Registration" or "Feature"; '
                  "reference is the layer the others are moved onto, or another image: "
                  "Drift(minus, reference=plus) lays minus onto plus, by the edges in both; region=(x, y, width, height) measures "
                  'there, region="all" in the whole image; a shift beyond a tenth of the image (and 8 pixels), or largest (pixels), '
                  "is an error. The panel's other settings: regions=5, subpixel=10, order=1, allow=(\"rotation\", \"scale\")"),
            Entry("ApplyDrift", "ApplyDrift(w, corrected)",
                  "move w by the drift correction that another stack got, corrected = Drift(other), as Apply Saved"),
            Entry("Shift", "Shift(w, dy, dx, order=1), Shift(w, {3: (1.2, -0.5)})",
                  "move every layer by dy rows and dx columns, or layers by their numbers"),
            Entry("Warp", "Warp(w, [[a, b, c], [d, e, f]])",
                  "warp: the pixel (x, y) goes to (a x + b y + c, d x + e y + f), as w2 in Interactive XMC(L)D"),
            Entry("Normalise", "Normalise(w, by, layers=None, leave_out=0)",
                  "divide by an image, by a stack (layer by layer, or by its layers=3 or the mean of "
                  "layers=(0, 4)), or by a spectrum or list with a number for each layer; leave_out=5: empty where the image "
                  "to divide by is below 5 % of its median light"),
            Entry("Normalize", "Normalize(w, by, layers=None, leave_out=0)", "the same as Normalise"),
            Entry("Flatten", 'Flatten(w, size=15, passes=1, method="gaussian", divide=False)',
                  "take away what changes slowly across the image: the image smoothed over size pixels, "
                  "subtracted or divided by"),
            Entry("Background", 'Background(w, order=1, method="surface", region=None)',
                  'subtract a fitted polynomial surface (order 1: a plane), or line by line: "x_profile", "y_profile"; '
                  "region: fitted there"),
            Entry("RotateImage", "RotateImage(w, angle, flip_y=False, flip_x=False)",
                  'turn by an angle in degrees, counter-clockwise; mirrored first. RotateImage(w, "FoVRot"): to the lab '
                  "by the image's own FoVRot"),
            Entry("Repeat", 'Repeat(w, "threshold_image", method="otsu")',
                  "a step by the name and settings that a history gives it, made again as Repeat Processing does"),
            Entry("XMCD", "XMCD(a, b, factor=1.0), XMCD(a, b, zero=(x, y, width, height)), XMCD(a, b, leave_out=5)",
                  "(a - f b) / (a + f b) of two images or stacks; the factor f makes b as bright as a. zero: a place without "
                  "magnetic signal, in pixels, where the result becomes zero. leave_out: the result is empty where a + f b is "
                  "below 5 % of its median light"),
            Entry("MakeStack", 'MakeStack([a, b, c], [0, 120, 240], "deg")',
                  "images and stacks of one size after each other as one stack, as Make Stack; with the values of its z axis, a "
                  "number for each layer, and their unit"),
            Entry("Stitch", 'Stitch([a, b, c], [(0, 0), (412, -7.5), (830.2, 3)], factors=None, offsets=None, blend="soft")',
                  "images of neighbouring regions as one large map, as Stitch Images saves it: the place (x, y) of each in "
                  "pixels to the right and down, a factor and an offset for each. Of stacks every layer; layers=[0, 2, 1]: one "
                  'of each; one stack instead of a list: its layers are the pieces. blend: "soft", "sharp" or "mean"'),
            Entry("MagnetizationMap", "MagnetizationMap(xmcd, directions=None, grazing=16, along=True, worst=20, leave_out=(), anyway=False)",
                  "the direction and size of the magnetization in every pixel, from one stack of finished XMCD images that lie on "
                  "each other, a layer for each direction of the light (three at least). directions: where the light goes on each "
                  "image in degrees, 0 to the right, 90 up; without them those of the z axis. grazing: the angle of the light to "
                  "the surface; along=False: the XMCD is positive where the magnetization points against the light; "
                  "leave_out=[4]: without the fourth layer. It prints three answers and stops when one is doubtful, unless "
                  "anyway=True; the maps go into a new folder"),
            Entry("Formula", 'Formula("where(w2 > 0.1, w1, nan)", w1, w2)',
                  "the formula of Image Calculation, layer by layer (log has base 10, ln is the natural logarithm)"),
            Entry("Spectrum", 'Spectrum(w, x, y, width, height, statistic="mean")',
                  'the mean, or "sum", of a rectangle (pixels) in every layer; Spectrum(w): of the whole image'),
            Entry("Keep", 'Keep(w, "name")', "keep w as a dataset under this name. Needed in a function of yours: a name you give there (a = …) is gone at its end"),
            Entry("Run", 'Run("averaged", "w034.tif"), Run("averaged", [file1, file2])',
                  "a macro of yours, as its window runs it: what it returns become datasets; a list is a run for each"),
            Entry("Export", 'Export(w, "avg.tif", overwrite=False)',
                  "write a file: .tif with the values, a picture (.png, .pdf …), a spectrum as .txt or .csv; into a folder under its own name"),
        ),
    ),
    Section(
        "Waves and folders",
        entries=(
            Entry("Duplicate", 'Duplicate(w, "new name")', "copy a wave (overwrites that name)"),
            Entry("Make", 'Make("w", 100), Make("img", (z, y, x), value=0) or Make("ts", (t, z, y, x))',
                  "a new wave filled with a value"),
            Entry("KillWaves", "KillWaves(w1, w2, …)", "remove waves"),
            Entry("Rename", 'Rename(w, "new name")', "rename a wave"),
            Entry("Display", "Display(w1, …)", "open a viewer for each wave"),
            Entry("Interp2D", "Interp2D(img, x, y)", "between the pixels of an image (bilinear, NaN outside); x and y in "
                  "its units, numbers or arrays"),
            Entry("Interp3D", "Interp3D(stack, x, y, z)", "between the pixels and layers of a stack (trilinear, NaN outside)"),
            Entry("W", 'W("root:folder:name")', "any wave by name or path"),
            Entry("WaveList", "WaveList()", "the waves and folders here"),
            Entry("ls", "ls()", "the same as WaveList()"),
            Entry("SetDataFolder", 'SetDataFolder("root:sub")', "change the current data folder"),
            Entry("cd", 'cd("..")', "the same as SetDataFolder"),
            Entry("GetDataFolder", "GetDataFolder()", "the current data folder"),
            Entry("pwd", "pwd()", "the same as GetDataFolder()"),
            Entry("NewDataFolder", 'NewDataFolder("name")', "a new folder in the current folder"),
            Entry("Undo", "Undo()", "revert the last command (up to 10)"),
            Entry("Commands", "Commands()", "print every command with what it takes"),
            Entry("Print", "Print(…)", "print values"),
        ),
    ),
    Section(
        "Numbers",
        entries=(
            Entry("mean", "mean(w)", "mean of all points (NaN ignored)"),
            Entry("WaveMax", "WaveMax(w)", "largest value"),
            Entry("WaveMin", "WaveMin(w)", "smallest value"),
            Entry("numpnts", "numpnts(w)", "number of points"),
        ),
    ),
    Section(
        "Python and the scripting API",
        rules=(
            Rule("w1.xr", "the xarray data (axes, attributes): w1.xr.mean(\"x\")"),
            Rule("np.log(w1)", "numpy works on waves"),
            Rule("session.list()", "every dataset with its path and shape"),
            Rule('data["root/source"]', "a copy of a dataset as xarray"),
            Rule('session.apply("bin", "root/source", name="b", z=1, y=2, x=2)',
                 "run an athina operation with provenance"),
        ),
        runnable=True,
    ),
)


def sections(mode: str) -> tuple:
    """The guide of a console mode."""
    if mode == "python":
        return _PYTHON_SECTIONS
    if mode == "igor":
        return _IGOR_RULES + _IGOR_OPERATIONS + _function_sections() + _matrixop_sections() + _IGOR_EXTRAS
    raise ValueError(f"Unknown console mode: {mode!r}")


def entries(mode: str) -> list[Entry]:
    return [entry for section in sections(mode) for entry in section.entries]


def insertables(mode: str) -> list[str]:
    """What the guide's links put on the command line, by link number."""
    items: list[str] = []
    for section in sections(mode):
        if section.runnable:
            items.extend(rule.code for rule in section.rules)
        items.extend(entry.template(mode) for entry in section.entries)
    return items


def _matches(query: str, *texts: str) -> bool:
    query = query.casefold().strip()
    return not query or any(query in text.casefold() for text in texts)


# ------------------------------------------------------------- renderers


def text_lines(mode: str) -> list[str]:
    """Plain text for ``Commands``."""
    lines: list[str] = []
    for section in sections(mode):
        if not section.entries:
            continue
        lines.append(section.title)
        for entry in section.entries:
            lines.append(f"  {entry.syntax}")
            lines.append(f"      {entry.text}")
    return lines


def html(mode: str, query: str = "", *, text: str = "#202124", muted: str = "#5f6368",
         code: str = "#1a4fa0", rule: str = "#e3e3e3") -> str:
    """The guide as HTML for a QTextBrowser; ``query`` filters it.

    Commands and runnable examples are links ``insert:<n>``, numbered as in
    :func:`insertables`.
    """
    esc = _html.escape
    searching = bool(query.strip())
    parts = [f"<html><body style='color:{text}; font-size:12px'>"]
    number = 0
    shown = 0
    for section in sections(mode):
        rows: list[str] = []
        for item in section.rules:
            link = number if section.runnable else None
            number += 1 if section.runnable else 0
            if not _matches(query, item.code, item.text):
                continue
            label = f"<code style='color:{code}'>{esc(item.code)}</code>"
            if link is not None:
                label = f"<a href='insert:{link}' style='text-decoration:none'>{label}</a>"
            rows.append(
                f"<tr><td style='white-space:pre-wrap' width='46%'>{label}</td>"
                f"<td style='color:{muted}'>{esc(item.text)}</td></tr>"
            )
        for entry in section.entries:
            link = number
            number += 1
            if not _matches(query, entry.name, entry.syntax, entry.text):
                continue
            rows.append(
                "<tr><td width='46%'>"
                f"<a href='insert:{link}' style='text-decoration:none'>"
                f"<code style='color:{code}'>{esc(entry.syntax)}</code></a></td>"
                f"<td style='color:{muted}'>{esc(entry.text)}</td></tr>"
            )
        intro = section.intro if not searching else ""
        if not rows and not intro:
            continue
        shown += len(rows)
        parts.append(
            f"<p style='margin:12px 0 4px 0; font-weight:600; font-size:13px'>{esc(section.title)}</p>"
        )
        if intro:
            parts.append(f"<p style='margin:0 0 4px 0; color:{muted}'>{esc(intro)}</p>")
        if rows:
            parts.append(
                f"<table width='100%' cellspacing='0' cellpadding='3' "
                f"style='border-top:1px solid {rule}'>" + "".join(rows) + "</table>"
            )
    if searching and not shown:
        parts.append(f"<p style='color:{muted}'>Nothing matches “{esc(query)}”.</p>")
    parts.append("</body></html>")
    return "".join(parts)


def _rst(text: str) -> str:
    """(Quotation marks, too, for lines that are copied from the page: the
    manual turns others into curly ones, which Python does not take.)"""
    return re.sub(r"([\\*|`_\"'])", r"\\\1", text)


def rst() -> str:
    """The manual page ``console_guide.rst``."""
    out = [
        ".. This page is generated by: python -m pyathina.console_help > docs/console_guide.rst",
        "",
        "Console guide",
        "=============",
        "",
        "The **?** button at the top right of the console window (or **F1**) opens",
        "this guide as a panel beside the command line, for the current mode. Type",
        "in its search field to filter it, and click a command or an example to",
        "put it on the command line. ``Commands`` prints the list in the console.",
        ":doc:`scripting` explains both modes.",
        "",
    ]
    for mode in MODES:
        heading = TITLES[mode]
        out += [heading, "-" * len(heading), ""]
        for section in sections(mode):
            out += [section.title, "~" * len(section.title), ""]
            if section.intro:
                out += [_rst(section.intro), ""]
            rows = [(r.code, r.text) for r in section.rules] + [(e.syntax, e.text) for e in section.entries]
            if not rows:
                continue
            out += [
                ".. list-table::",
                "   :widths: 45 55",
                "",
            ]
            for code, text in rows:
                out += [f"   * - ``{code}``", f"     - {_rst(text)}"]
            out.append("")
    return "\n".join(out).rstrip() + "\n"


if __name__ == "__main__":  # python -m pyathina.console_help > docs/console_guide.rst
    print(rst(), end="")
