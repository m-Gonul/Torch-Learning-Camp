const headings = document.querySelectorAll(".source-reader h2[id]");

for (const heading of headings) {
  const blocks = [];
  for (let section = heading.nextElementSibling; section && section.tagName !== "H2"; section = section.nextElementSibling) {
    if (section.matches("pre.python") || section.querySelector("code.language-python")) {
      blocks.push(section.textContent.trimEnd());
    }
  }
  if (!blocks.length) continue;

  const code = [
    `# ${heading.textContent}`,
    "# PyTorch Tutorials · Türkçe çeviri ve uyarlama",
    "# Lisans: LICENSE-pytorch-tutorials.txt",
    "# https://github.com/pytorch/tutorials/blob/5277794075fd393cf24f139ac978f96bc06b5aa3/LICENSE",
    "",
    blocks.join("\n\n"),
    "",
  ].join("\n");
  const link = document.createElement("a");
  link.className = "button section-download";
  link.download = `pytorch-${heading.id}.py`;
  link.textContent = "Bölümün Python kodunu indir";
  link.href = URL.createObjectURL(new Blob([code], { type: "text/x-python;charset=utf-8" }));
  heading.after(link);
}
