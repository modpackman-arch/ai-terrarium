// Only the world overview decodes the seeded distribution. Individual maps
// pass the shared drawing functions their own dated observations instead.
const environmentFields = {
  wood_percent: "wood-percent", stone_percent: "stone-percent", stock: "resource-stock",
  capacity: "inventory-capacity", regrow_every: "regrow-every", day_length: "day-length",
};
const environmentActions = new Set(["gather", "drop", "build", "dismantle", "environment_change"]);

function setEnvironmentOptions() {
  const off = !el("interactive-environment").checked;
  el("environment-options").hidden = el("environment-options").disabled = off;
}

function copyEnvironment(config) {
  el("interactive-environment").checked = Boolean(config);
  for (const [key, id] of Object.entries(environmentFields)) el(id).value = config?.[key] ?? el(id).defaultValue;
  el("construction").checked = config?.construction ?? true;
  setEnvironmentOptions();
}

function environmentConfig() {
  if (!el("interactive-environment").checked) return null;
  const config = {construction: el("construction").checked};
  for (const [key, id] of Object.entries(environmentFields)) config[key] = el(id).valueAsNumber;
  return config;
}

function materialText(items) {
  return [items.wood && items.wood + " wood", items.stone && items.stone + " stone"].filter(Boolean).join(" · ") || "Empty";
}

function inventoryText(items, capacity) {
  const total = (items.wood || 0) + (items.stone || 0);
  return "Inventory " + total + "/" + capacity + " · " + materialText(items);
}

function siteAt(env, x, y, width) {
  const tile = env.tiles[x + "," + y];
  if (tile) return {
    wood: (tile.stock.wood || 0) + (tile.loose.wood || 0),
    stone: (tile.stock.stone || 0) + (tile.loose.stone || 0),
    structure: tile.structure, owner: tile.owner,
  };
  const flags = Number(env.layout[y * width + x]);
  return {wood: flags & 1 ? env.config.stock : 0, stone: flags & 2 ? env.config.stock : 0};
}

function drawMaterials(ctx, x, y, size, items) {
  const r = Math.min(4, size * .27);
  if (items.wood) {
    const cx = items.stone ? x - r * .84 : x;
    ctx.fillStyle = "#a4eac4";
    ctx.beginPath();
    ctx.moveTo(cx, y - r * 1.25);
    ctx.lineTo(cx + r, y + r * .7);
    ctx.lineTo(cx - r, y + r * .7);
    ctx.fill();
  }
  if (items.stone) {
    const cx = items.wood ? x + r * .84 : x;
    ctx.fillStyle = "#d4daf4";
    ctx.fillRect(cx - .72 * r, y - .72 * r, 1.44 * r, 1.44 * r);
  }
}

function drawStructure(ctx, x, y, size, name) {
  const r = Math.min(10, Math.max(4, size * .44));
  ctx.beginPath();
  if (name === "lookout") {
    ctx.moveTo(x, y - r);
    ctx.lineTo(x + r, y + .7 * r);
    ctx.lineTo(x - r, y + .7 * r);
    ctx.closePath();
  } else {
    ctx.arc(x, y, r * .83, 0, Math.PI * 2);
  }
  ctx.fillStyle = "#1c211e";
  ctx.fill();
  ctx.strokeStyle = name === "lookout" ? "#ffb574" : "#ffbada";
  ctx.lineWidth = 2;
  ctx.stroke();
}

function paintEnvironment(ctx, state, dx, dy, view) {
  const {environment: env, width, height, agents} = state;
  if (env.light === "night") {
    ctx.fillStyle = "rgba(12, 22, 60, .4)";
    ctx.fillRect(0, 0, width * dx, height * dy);
  }
  const size = Math.min(dx, dy);
  const endX = Math.min(width, Math.ceil((view.left + 1 / view.zoom) * width));
  const endY = Math.min(height, Math.ceil((view.top + 1 / view.zoom) * height));
  for (let y = Math.floor(view.top * height); y < endY; y++) {
    for (let x = Math.floor(view.left * width); x < endX; x++) {
      const site = siteAt(env, x, y, width);
      if (site.wood || site.stone) drawMaterials(ctx, (x + .5) * dx, (y + .5) * dy, size, site);
      // Occupied structures are drawn inside the agent marker.
      if (site.structure && !agents.some(agent => agent.x === x && agent.y === y)) {
        drawStructure(ctx, (x + .5) * dx, (y + .5) * dy, size, site.structure);
      }
    }
  }
}

function showEnvironment(state, selectedTile, worldVisible) {
  const env = state.environment;
  el("environment-panel").hidden = !env || !worldVisible;
  if (!env || !worldVisible) return;
  const {config, light, totals} = env;
  const phase = light === "night" ? "Night" : "Day";
  const growth = config.regrow_every;
  el("environment-clock").textContent = [
    light && phase, growth ? "Wood regrows every " + growth + (growth === 1 ? " round" : " rounds") : "Fixed supply",
    "Capacity " + config.capacity,
  ].filter(Boolean).join(" · ");
  el("stored-heading").hidden = !state.society;
  el("environment-totals").replaceChildren(...Object.entries(totals).map(([name, amounts]) => {
    const row = node("tr");
    row.append(node("th", name === "wood" ? "Wood" : "Stone"));
    for (const key of ["available", "carried", "stored", "built", "regrown"]) {
      if (key in amounts) row.append(node("td", amounts[key]));
    }
    return row;
  }));
  const tile = el("environment-tile");
  if (!selectedTile) {
    tile.textContent = "Select a tile or use the map’s arrow keys to inspect materials and structures.";
    return;
  }
  const [x, y] = selectedTile;
  const site = siteAt(env, x, y, state.width);
  tile.textContent = "Tile (" + x + ", " + y + ") · " + materialText(site) +
    (site.structure ? " · " + site.structure + " built by Agent " + site.owner : "");
}

function describeEnvironment(item) {
  if (item.kind === "environment_change") {
    return ["Round " + item.round + " completed", item.light && (item.light === "night" ? "Night begins" : "Day begins"),
      item.regrown && item.regrown + " wood regrown"].filter(Boolean).join(" · ");
  }
  return "Agent " + item.agent + " · " + actionNames[item.kind] + " " + (item.material || item.structure) +
    " at (" + item.location.join(", ") + ")";
}
