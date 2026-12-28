// Keep the interactive presentation usable on a classroom PC without Node or a web server.
import { readFileSync, writeFileSync } from 'node:fs'
import { URL } from 'node:url'

const index = new URL('../dist/index.html', import.meta.url)
const read = path => readFileSync(path, 'utf8')
let html = read(index)
const entry = html.match(/<script type="module"[^>]+src="([^"]+)"[^>]*><\/script>/)
const style = html.match(/<link rel="stylesheet"[^>]+href="([^"]+)"[^>]*>/)
if (!entry || !style) throw Error('Expected the Vite entry and stylesheet in dist/index.html.')
const stylesheet = new URL(style[1], index)
const css = read(stylesheet).replace(/url\(["']?([^)"']+\.woff2?)["']?\)/g, (_, font) => {
  const bytes = readFileSync(new URL(font, stylesheet))
  return `url(data:font/${font.split('.').at(-1)};base64,${bytes.toString('base64')})`
})
const js = read(new URL(entry[1], index)).replace(/<\/script/gi, '<\\/script')
html = html.replace(style[0], () => `<style>${css}</style>`)
  .replace(entry[0], () => `<script type="module">
if (!location.hash) location.hash = 'presentation';
${js}
</script>`)
if (/url\(["']?(\.\/|\/assets\/)|<(?:script|link) [^>]*(?:src|href)="\.\/assets\//.test(html)) {
  throw Error('Found an external build asset in the offline document.')
}
writeFileSync(new URL('PAGP-Lab.html', index), html)
writeFileSync(new URL('PAGP-GPU.html', index), html.replace("if (!location.hash) location.hash = 'presentation';", ''))
console.log('Created dist/PAGP-Lab.html and dist/PAGP-GPU.html')
