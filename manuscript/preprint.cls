%% preprint.cls — Journal-neutral academic preprint LaTeX class
%% Provides clean metadata, theorem environments, and natbib bibliography styling
%% for compiling manuscript/main.tex and manuscript/supplementary.tex.

\NeedsTeXFormat{LaTeX2e}
\ProvidesClass{preprint}[2026/01/01 Journal-neutral academic preprint class]

\DeclareOption{pdflatex}{}
\DeclareOption{iicol}{}
\DeclareOption{referee}{}
\DeclareOption{lineno}{}
\DeclareOption*{\PassOptionsToClass{\CurrentOption}{article}}
\ProcessOptions\relax

\LoadClass[10pt,a4paper,twoside]{article}

\RequirePackage[margin=2.2cm,headheight=14pt]{geometry}
\RequirePackage{amsmath,amssymb,amsfonts,amsthm}
\RequirePackage{graphicx}
\RequirePackage{booktabs}
\RequirePackage{xcolor}
\RequirePackage{fancyhdr}
\RequirePackage[numbers,sort&compress]{natbib}
\RequirePackage[colorlinks=true,linkcolor=blue!60!black,citecolor=blue!60!black,urlcolor=blue!60!black]{hyperref}

\definecolor{accentblue}{RGB}{0,75,135}

%% Metadata commands
\gdef\@shorttitle{}
\renewcommand{\title}[2][]{%
  \gdef\@shorttitle{#1}%
  \gdef\@title{#2}%
}

\newcounter{pp@authcnt}
\gdef\pp@authors{}
\gdef\pp@emails{}
\gdef\pp@affils{}

\newcommand{\fnm}[1]{#1}
\newcommand{\sur}[1]{#1}
\newcommand{\orgdiv}[1]{#1}
\newcommand{\orgname}[1]{#1}
\newcommand{\orgaddress}[1]{#1}
\newcommand{\street}[1]{#1}
\newcommand{\city}[1]{#1}
\newcommand{\postcode}[1]{#1}
\newcommand{\state}[1]{#1}
\newcommand{\country}[1]{#1}

\renewcommand{\author}{\@ifstar{\pp@authorstar}{\pp@authornostar}}
\newcommand{\pp@authorstar}[2][]{%
  \stepcounter{pp@authcnt}%
  \ifnum\value{pp@authcnt}>1\g@addto@macro\pp@authors{, }\fi
  \g@addto@macro\pp@authors{#2\textsuperscript{#1*}}%
}
\newcommand{\pp@authornostar}[2][]{%
  \stepcounter{pp@authcnt}%
  \ifnum\value{pp@authcnt}>1\g@addto@macro\pp@authors{, }\fi
  \g@addto@macro\pp@authors{#2\if\relax\detokenize{#1}\relax\else\textsuperscript{#1}\fi}%
}

\newcommand{\email}[1]{%
  \g@addto@macro\pp@emails{\par\noindent\small\textsuperscript{*}Email: \href{mailto:#1}{\texttt{#1}}}%
}

\newcommand{\equalcont}[1]{%
  \g@addto@macro\pp@emails{\par\noindent\small #1}%
}

\newcommand{\affil}{\@ifstar{\pp@affilstar}{\pp@affilnostar}}
\newcommand{\pp@affilstar}[2][]{%
  \g@addto@macro\pp@affils{\par\noindent\small\textsuperscript{#1*}#2}%
}
\newcommand{\pp@affilnostar}[2][]{%
  \g@addto@macro\pp@affils{\par\noindent\small\textsuperscript{#1}#2}%
}

\gdef\@abstracttext{}
\renewcommand{\abstract}[1]{\gdef\@abstracttext{#1}}

\gdef\@keywordstext{}
\newcommand{\keywords}[1]{\gdef\@keywordstext{#1}}

\newcommand{\bmhead}[1]{%
  \vspace{1.0em}\noindent\textbf{#1}\par\vspace{0.3em}\noindent\ignorespaces%
}

\newenvironment{backmatter}{\par\vspace{1.0em}}{\par}

%% Theorem-like environments
\theoremstyle{plain}
\newtheorem{theorem}{Theorem}
\newtheorem{proposition}{Proposition}
\newtheorem{lemma}{Lemma}
\newtheorem{corollary}{Corollary}

\theoremstyle{definition}
\newtheorem{definition}{Definition}
\newtheorem{example}{Example}

\theoremstyle{remark}
\newtheorem{remark}{Remark}

%% Header and footer
\pagestyle{fancy}
\fancyhf{}
\fancyhead[LE,RO]{\small\thepage}
\fancyhead[LO]{\small\itshape\@shorttitle}
\fancyhead[RE]{\small\itshape Research draft}
\renewcommand{\headrulewidth}{0.4pt}

%% Title block
\renewcommand{\maketitle}{%
  \thispagestyle{plain}%
  \begin{flushleft}
    {\small\textcolor{accentblue}{\textbf{RESEARCH DRAFT}}\hfill\textit{Open-Science Preprint}}\par
    \vspace{0.8em}
    {\LARGE\bfseries\@title\par}
    \ifx\pp@authors\@empty\else
      \vspace{0.9em}
      {\normalsize\pp@authors\par}
    \fi
    \ifx\pp@affils\@empty\else
      \vspace{0.5em}
      {\pp@affils\par}
    \fi
    \ifx\pp@emails\@empty\else
      {\pp@emails\par}
    \fi
    \ifx\@abstracttext\@empty
      \ifx\@keywordstext\@empty
        \vspace{0.9em}
        \hrule height 0.8pt
        \vspace{1.0em}
      \else
        \vspace{0.9em}
        \hrule height 0.8pt
        \vspace{0.6em}
        \noindent\textbf{Keywords}\quad\@keywordstext\par
        \vspace{0.6em}
        \hrule height 0.8pt
        \vspace{1.0em}
      \fi
    \else
      \vspace{0.9em}
      \hrule height 0.8pt
      \vspace{0.6em}
      \noindent\textbf{Abstract}\quad\@abstracttext\par
      \ifx\@keywordstext\@empty\else
        \vspace{0.5em}
        \noindent\textbf{Keywords}\quad\@keywordstext\par
      \fi
      \vspace{0.6em}
      \hrule height 0.8pt
      \vspace{1.0em}
    \fi
  \end{flushleft}
}

\bibliographystyle{unsrtnat}
\endinput
