const societyActions = {
  propose_agreement: "Proposed an agreement", offer_trade: "Offered a trade", accept_proposal: "Accepted",
  decline_proposal: "Declined", cancel_proposal: "Cancelled", end_agreement: "Ended an agreement",
  deposit: "Deposited", withdraw: "Withdrew", post_sign: "Posted a sign", remove_sign: "Removed a sign",
  publish_entry: "Published", read_entry: "Read", remove_entry: "Removed a library entry",
};
const siteCategories = ["stores", "signs", "library"];
const societyLabels = {
  proposals: "Pending", agreements: "Active agreement", stores: "Store",
  signs: "Sign", library: "Library", reading: "Last reading",
};

function tradeTerms(item) {
  return item.request === "nothing" ? "Gift of 1 " + item.give : "1 " + item.give + " for 1 " + item.request;
}

function storeName(scope) {
  return scope === "public" ? "Public" : "Group " + scope;
}

function describeSociety(item) {
  const title = ["Agent " + item.agent, societyActions[item.kind]];
  if (item.to) title.push("Agent " + item.to);
  if (item.type === "trade") title.push(tradeTerms(item));
  if (item.type === "agreement" && item.kind.endsWith("_proposal")) title.push("Agreement");
  if (item.title) title.push(item.title);
  if (item.store) title.push("1 " + item.material + " · " + storeName(item.store));
  if (item.location) title.push("(" + item.location.join(", ") + ")");
  return title.join(" · ");
}

function siteSummary(site) {
  const count = (n, what) => n && n + " " + what + (n === 1 ? "" : "s");
  return [count(site.signs, "sign"), count(site.library, "library item"),
    count(site.stores, "store"), "Observed round " + site.round].filter(Boolean).join(" · ");
}

function drawCommunity(ctx, [x, y], dx, dy) {
  const size = Math.min(12, Math.max(7, Math.min(dx, dy) * .44));
  const left = (x + .5) * dx - size * .83, top = (y + .5) * dy - size;
  ctx.beginPath();
  ctx.moveTo(left, top + size);
  ctx.lineTo(left, top);
  ctx.lineTo(left + size, top);
  ctx.lineTo(left + size * .72, top + size * .33);
  ctx.lineTo(left + size, top + size * .67);
  ctx.lineTo(left, top + size * .67);
  ctx.strokeStyle = "#142628";
  ctx.lineWidth = 2;
  ctx.stroke();
  ctx.fillStyle = "#9bdce8";
  ctx.fill();
  ctx.fillRect(left, top, 1.5, size);
}

function drawSites(ctx, society, dx, dy) {
  const drawn = new Set();
  for (const category of siteCategories) {
    for (const {location} of society[category]) {
      const key = String(location);
      if (!drawn.has(key)) drawCommunity(ctx, location, dx, dy);
      drawn.add(key);
    }
  }
}

// A perspective supplies only recorded data. Never resolve a missing author
// or a private store against the observer's roster.
function societyRecord(category, item) {
  const article = node("article");
  const title = [societyLabels[category]];
  if (item.type) {
    if (category === "proposals") title.push(item.type);
    title.push(item.peer ? (item.outgoing ? "To " : "From ") + "Agent " + item.peer :
      "Agent " + item.from + " → Agent " + item.to);
  } else if (item.store) {
    title.push(storeName(item.store));
  } else {
    const author = item.author || item.from;
    title.push(item.own ? "Own" : author ? "Agent " + author : "Unknown author");
  }
  if (item.location) title.push("(" + item.location.join(", ") + ")");
  article.append(node("strong", title.join(" · ")));
  if (item.title) article.append(node("p", item.title));
  if (item.text) article.append(node("p", item.text));
  if (item.give) article.append(node("p", tradeTerms(item)));
  if (item.stock) article.append(node("p", materialText(item.stock)));
  const meta = [item.round && "Round " + item.round, item.accepted && "Accepted round " + item.accepted, item.ref];
  if (item.ref) article.append(node("small", meta.filter(Boolean).join(" · ")));
  return article;
}

function showSociety(data, tile, worldVisible) {
  el("community-key").hidden = !data;
  el("society-panel").hidden = !data || !worldVisible;
  if (!data || !worldVisible) return;
  const select = el("society-category");
  const selected = select.value;
  for (const option of select.options) {
    if (option.value === "tile") {
      option.textContent = tile ? "Tile (" + tile.join(", ") + ")" : "Selected tile";
      option.disabled = !tile;
    } else if (option.value !== "all") {
      option.textContent = option.textContent.split(" · ")[0] + " · " + data[option.value].length;
    }
  }
  el("society-totals").textContent = "World overview · Includes private terms and group stores. Select a tile to inspect its records.";
  const categories = selected === "tile" ? siteCategories : selected === "all" ? Object.keys(data) : [selected];
  const entries = categories.flatMap(category => data[category]
    .filter(row => selected !== "tile" || String(row.location) === String(tile))
    .map(row => societyRecord(category, row)));
  el("society-records").replaceChildren(...(entries.length ? entries.reverse() : [node("p", "No records here.", "hint")]));
}

function showObservedSociety(panel, obs) {
  const data = obs.view.society;
  panel.hidden = !data;
  if (!data) return;
  panel.querySelector("[data-society-note]").textContent = "Observed in round " + obs.round +
    " at (" + obs.view.location.join(", ") + ") · Before the action" + (data.partial ? " · Some records omitted" : "");
  const rows = [];
  for (const category of Object.keys(societyLabels)) {
    if (!data[category]) continue;
    const items = category === "reading" ? [data.reading] : data[category];
    rows.push(...items.map(row => societyRecord(category, row)));
  }
  panel.querySelector(".society-entries").replaceChildren(...(rows.length ? rows : [node("p", "No visible records.", "hint")]));
}
