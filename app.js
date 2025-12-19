const fileSelect = document.getElementById("fileSelect");
const indexInput = document.getElementById("indexInput");
const boardEl = document.getElementById("board");
const prevBtn = document.getElementById("prevBtn");
const nextBtn = document.getElementById("nextBtn");
const randomBtn = document.getElementById("randomBtn");
const fileInput = document.getElementById("fileInput");

const builtInFiles = [
  "generated_puzzles/difficulty_depth_2.json",
  "generated_puzzles/difficulty_depth_3.json",
];

let puzzles = [];
let currentIndex = 0;

function clueLabel(value) {
  if (value === null || value === undefined) return "";
  return `|${value}|`;
}

function updateMeta(puzzle) {
  if (!puzzle) return;
}

function renderBoard(puzzle) {
  boardEl.innerHTML = "";
  if (!puzzle) return;

  const rowClues = puzzle.row_clues || [];
  const colClues = puzzle.col_clues || [];
  const grid = puzzle.puzzle || [];

  for (let r = -1; r < 9; r += 1) {
    for (let c = -1; c < 9; c += 1) {
      const cell = document.createElement("div");
      cell.classList.add("cell");

      const isCorner = r === -1 && c === -1;
      const isRowClue = c === -1 && r >= 0;
      const isColClue = r === -1 && c >= 0;

      if (isCorner) {
        cell.classList.add("clue", "corner");
        cell.textContent = "";
      } else if (isRowClue) {
        cell.classList.add("clue");
        cell.textContent = clueLabel(rowClues[r]);
      } else if (isColClue) {
        cell.classList.add("clue");
        cell.textContent = clueLabel(colClues[c]);
      } else {
        const value = grid[r]?.[c] ?? 0;
        cell.textContent = value === 0 ? "" : value;
        cell.dataset.empty = value === 0 ? "true" : "false";

        const rowIndex = r + 1;
        const colIndex = c + 1;
        if (rowIndex % 3 === 0) cell.classList.add("block-bottom");
        if (colIndex % 3 === 0) cell.classList.add("block-right");
        if (rowIndex === 1) cell.classList.add("block-top");
        if (colIndex === 1) cell.classList.add("block-left");
      }

      if (r === -1 || c === -1) {
        if (r === -1 && c >= 0 && (c + 1) % 3 === 0) {
          cell.classList.add("block-right");
        }
        if (c === -1 && r >= 0 && (r + 1) % 3 === 0) {
          cell.classList.add("block-bottom");
        }
      }

      boardEl.appendChild(cell);
    }
  }
}

function setIndex(nextIndex) {
  if (!puzzles.length) return;
  const max = puzzles.length - 1;
  const safeIndex = Math.max(0, Math.min(nextIndex, max));
  currentIndex = safeIndex;
  indexInput.value = currentIndex;
  renderBoard(puzzles[currentIndex]);
  updateMeta(puzzles[currentIndex]);
}

async function loadBuiltIn(filePath) {
  try {
    const response = await fetch(filePath, { cache: "no-store" });
    if (!response.ok) throw new Error("Failed to fetch JSON.");
    const data = await response.json();
    if (!Array.isArray(data) || data.length === 0) {
      throw new Error("JSON file has no puzzles.");
    }
    puzzles = data;
    setIndex(0);
  } catch (err) {
    puzzles = [];
    renderBoard(null);
    updateMeta(null);
  }
}

function loadFromFile(file) {
  const reader = new FileReader();
  reader.onload = () => {
    try {
      const data = JSON.parse(reader.result);
      if (!Array.isArray(data) || data.length === 0) {
        throw new Error("JSON file has no puzzles.");
      }
      puzzles = data;
      setIndex(0);
    } catch (err) {
      puzzles = [];
      renderBoard(null);
      updateMeta(null);
    }
  };
  reader.readAsText(file);
}

function init() {
  builtInFiles.forEach((filePath) => {
    const option = document.createElement("option");
    option.value = filePath;
    option.textContent = filePath;
    fileSelect.appendChild(option);
  });

  fileSelect.addEventListener("change", (event) => {
    loadBuiltIn(event.target.value);
  });

  indexInput.addEventListener("change", (event) => {
    setIndex(Number(event.target.value || 0));
  });

  prevBtn.addEventListener("click", () => {
    setIndex(currentIndex - 1);
  });

  nextBtn.addEventListener("click", () => {
    setIndex(currentIndex + 1);
  });

  randomBtn.addEventListener("click", () => {
    if (!puzzles.length) return;
    const randomIndex = Math.floor(Math.random() * puzzles.length);
    setIndex(randomIndex);
  });

  fileInput.addEventListener("change", (event) => {
    const file = event.target.files?.[0];
    if (file) loadFromFile(file);
  });

  if (builtInFiles.length) {
    fileSelect.value = builtInFiles[0];
    loadBuiltIn(builtInFiles[0]);
  }
}

init();
