// Bundle the files the harness actually uses. The dashboard does not execute them.
const files = import.meta.glob([
  '../../kernels/*/ref.c',
  '../../kernels/*/expert/*.{c,cu,py}',
], { query: '?raw', import: 'default', eager: true })

export const code = {}
for (const [path, text] of Object.entries(files)) {
  const [, kernel, file] = path.match(/kernels\/([^/]+)\/(?:expert\/)?([^/]+)\.\w+$/)
  const variant = ({ ref: 'serial', cuda_cublas: 'cublas' })[file] ?? file
  ;(code[kernel] ??= {})[variant] = text
}
