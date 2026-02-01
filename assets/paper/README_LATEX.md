# LaTeX 编译说明

## ✅ 编译成功！

两个PDF文件已成功生成：
- `main.pdf` - 原始模板（2页，31KB）
- `main_simplified.pdf` - 包含摘要的版本（4页，86KB）

## 文件说明

### main.tex
- 原始MCM模板
- 已修改为使用标准Times字体（避免newtx包依赖问题）
- 团队编号：2628056
- 问题：C

### main_simplified.tex
- 包含完整摘要和部分内容的版本
- 已添加我们项目的摘要
- 包含目录和部分章节框架

## 编译命令

```bash
cd assets/paper

# 编译原始模板
pdflatex main.tex

# 编译包含内容的版本
pdflatex main_simplified.tex

# 如果有参考文献，需要运行：
pdflatex main.tex
bibtex main
pdflatex main.tex
pdflatex main.tex
```

## 已安装的LaTeX包

在编译过程中安装了以下包：
- newtx
- xpatch
- xstring
- mweights
- fontaxes
- carlisle
- fancyhdr
- collection-fontsrecommended

## 修改说明

原始模板使用`newtxtext`和`newtxmath`字体包，但这些包依赖`centernot.sty`等文件，在某些TeX发行版中可能缺失。

**解决方案**：将字体包替换为标准的`times`包：

```latex
% 原始（可能有问题）
\usepackage{newtxtext}
\usepackage{newtxmath}

% 修改后（兼容性更好）
\usepackage{times}
% 注释掉 newtxmath
```

这样可以确保在大多数LaTeX环境中都能成功编译。

## 下一步

1. **完善内容**：在`main_simplified.tex`基础上继续添加：
   - 模型开发详细内容
   - 结果分析
   - 图表（从`outputs/`目录引用）
   - 参考文献

2. **添加图表**：
   ```latex
   \begin{figure}[htbp]
   \centering
   \includegraphics[width=0.8\textwidth]{partner_effects_detailed.png}
   \caption{Partner Effects Analysis}
   \label{fig:partner}
   \end{figure}
   ```

3. **添加表格**：
   ```latex
   \begin{table}[htbp]
   \centering
   \caption{Model Performance Metrics}
   \begin{tabular}{lc}
   \hline
   Metric & Value \\
   \hline
   Elimination Accuracy & 52.27\% \\
   Bottom-2 Hit Rate & 79.92\% \\
   \hline
   \end{tabular}
   \end{table}
   ```

4. **参考文献**：创建`references.bib`文件并使用BibTeX

## 图表路径

已配置图表路径包含`outputs/`目录：
```latex
\graphicspath{{.}{../../outputs/}}
```

可以直接引用`outputs/`中的图表文件。

## 页数限制

MCM要求论文不超过25页。当前框架约4页，还有充足空间添加：
- 详细模型推导
- 结果分析和图表
- 敏感性分析
- 结论和建议

## 常见问题

**Q: 编译时出现字体错误？**
A: 确保使用修改后的版本（使用`times`而非`newtx`）

**Q: 图片无法显示？**
A: 检查图片路径和文件扩展名，确保图片在`outputs/`目录中

**Q: 如何添加更多章节？**
A: 使用`\section{}`、`\subsection{}`等命令

**Q: 如何调整页边距？**
A: 修改geometry设置：
```latex
\geometry{left=1in,right=0.75in,top=1in,bottom=1in}
```

## 提交要求

MCM提交要求：
- PDF格式
- 文件名：团队编号.pdf（如：2628056.pdf）
- 不超过25页
- 12号字体
- 不包含学校、导师或队员姓名

## 编译成功确认

✅ main.tex 编译成功
✅ main_simplified.tex 编译成功
✅ 生成的PDF可以正常打开
✅ 摘要页格式正确
✅ 团队编号和问题标识正确

---

**准备就绪！可以开始撰写完整论文了。**
