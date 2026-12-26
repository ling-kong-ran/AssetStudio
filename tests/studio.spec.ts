import { test, type Page } from '@playwright/test'
import { design } from './fixtures/vfxDesigns'
import { expect, openDesign, openWorkshop, runCommand } from './fixtures/vfxWorkshop'

// The VFX workshop's scene: instances of an effect, the time cursor, the moving anchor, saved scenes and the
// narrow layout. The workshop carries no finished effects (they are cloud presets, tests/vfx-cloud-library.spec.ts), so
// each test starts from one effect opened from a source.json file, "测试护盾", which is also what the library then offers.

interface Item {
  id: string
  name: string
  color: string
  scale: number
  anchor?: 'preview'
  x: number
  z: number
  visible: boolean
}

async function readItems(page: Page): Promise<Item[]> {
  return page.evaluate(() => JSON.parse(localStorage.getItem('asset-studio.v1.vfx-lab-draft') || '{"items":[]}').items)
}

/** The name a test saves its scene under. The library outlives a run, so it is another one each time. */
let saved = ''
const track = (page: Page, name = '测试护盾') => page.getByRole('button', { name: `选中轨道 ${name}`, exact: true })

/** The workshop with one effect placed (selected, alone in the preview). */
async function withEffect(page: Page) {
  await openWorkshop(page)
  await openDesign(page, 'shield', '测试护盾')
  await expect(track(page)).toBeVisible()
}

test.beforeEach(() => {
  // Software WebGL and a lazily loaded workshop: every step can be slow, and the scene never stops drawing.
  test.setTimeout(600_000)
  saved = `特效试放 ${Date.now()}`
})

test('拖放在地面落点创建独立实例，修改单条轨道可以撤回', async ({ page }) => {
  await withEffect(page)
  const add = page.getByRole('button', { name: '添加测试护盾到场景' })
  const canvas = page.getByTestId('viewport').locator('canvas')
  await expect(canvas).toBeVisible()
  const bounds = await canvas.boundingBox()
  if (!bounds) throw new Error('场景画布缺少可用的拖放区域')
  await add.dragTo(canvas, { targetPosition: { x: bounds.width * 0.7, y: bounds.height * 0.68 } })

  const first = page.getByRole('button', { name: '隐藏 测试护盾', exact: true })
  const second = page.getByRole('button', { name: '隐藏 测试护盾 2', exact: true })
  await expect(first).toBeVisible()
  await expect(second).toBeVisible()
  const initial = await readItems(page)
  expect(initial).toHaveLength(2)
  expect(initial[0].id).not.toBe(initial[1].id)
  expect(Math.hypot(initial[1].x - initial[0].x, initial[1].z - initial[0].z)).toBeGreaterThan(0.01)

  const orange = page.getByRole('button', { name: '预设颜色：熔岩橙' })
  await orange.click()
  await expect(orange).toHaveAttribute('aria-pressed', 'true')
  await expect.poll(async () => (await readItems(page)).map(item => item.color)).toEqual([initial[0].color, '#fb923c'])
  await page.getByRole('button', { name: '撤销', exact: true }).click()
  await expect.poll(() => readItems(page)).toEqual(initial)

  await second.click()
  await expect(page.getByRole('button', { name: '显示 测试护盾 2', exact: true })).toBeVisible()
  await expect(first).toBeVisible()
  await page.getByRole('button', { name: '撤销', exact: true }).click()
  await expect(second).toBeVisible()
  await expect.poll(() => readItems(page)).toEqual(initial)
})

test('内容与画布独立，跳尾按实际帧数，隐藏后不可播放', async ({ page }) => {
  await openWorkshop(page)
  const play = page.getByRole('button', { name: '播放场景', exact: true })
  await expect(play).toBeDisabled()
  await openDesign(page, 'shield', '测试护盾')
  await expect(track(page)).toBeVisible()
  const length = design('shield').design.phases.reduce((n, p) => n + p.frames * p.repeats, 0)
  const cursor = page.getByRole('slider', { name: '时间游标' })
  await page.getByRole('button', { name: '跳到结尾', exact: true }).click()
  await expect(cursor).toHaveValue(String(length - 1))
  await expect(page.getByLabel('当前时间码')).toContainText((length / 30).toFixed(2) + ' s')
  await expect.poll(async () => (await readItems(page)).length).toBe(1)
  const item = (await readItems(page))[0]
  await runCommand(page, { type: 'item.update', id: item.id, patch: { startFrame: 184 } })
  await page.getByRole('button', { name: '跳到结尾', exact: true }).click()
  await expect(cursor).toHaveValue(String(183 + length))
  await page.getByRole('button', { name: '隐藏 测试护盾', exact: true }).click()
  await expect(play).toBeDisabled()
})

test('短特效按内容末帧停止，不播放画布余量', async ({ page }) => {
  await openWorkshop(page)
  await openDesign(page, 'melee_slash', '短段')
  await expect(track(page, '短段')).toBeVisible()
  const output = page.getByLabel('当前时间码')
  const cursor = page.getByRole('slider', { name: '时间游标' })
  const loop = page.getByRole('button', { name: '循环播放', exact: true })
  if (await loop.getAttribute('aria-pressed') === 'true') await loop.click()
  await expect(output).toContainText('0.87 s · 26 帧')
  await expect(cursor).toHaveAttribute('max', '179')
  await page.getByRole('button', { name: '播放场景', exact: true }).click()
  await expect(cursor).toHaveValue('25')
  await expect(page.getByRole('button', { name: '播放场景', exact: true })).toBeVisible()
  await expect(output).toContainText('00:25')
})

test('特效后台更新保留声音输入、焦点与已上传附件', async ({ page }) => {
  await openWorkshop(page)
  const sound = page.getByRole('button', { name: '音效工坊', exact: true })
  await sound.click()
  const input = page.getByRole('textbox', { name: '音效 AI 指令栏' })
  await input.fill('保留起音，缩短尾音')
  await page.locator('.sfx-composer input[type=file]').first().setInputFiles({
    name: 'notes.txt', mimeType: 'text/plain', buffer: Buffer.from('现场听感')
  })
  await expect(page.locator('.sfx-composer')).toContainText('notes.txt')
  await input.focus()
  await input.dispatchEvent('compositionstart')
  for (const noteId of ['one', 'two']) {
    for (const active of [true, false])
      await runCommand(page, { type: 'ai.live.status', scope: 'vfx', noteId, active, frame: 23 })
  }
  await expect(input).toBeFocused()
  await input.dispatchEvent('compositionend')
  await expect(input).toHaveValue('保留起音，缩短尾音')
  await page.getByRole('button', { name: '特效工坊', exact: true }).click()
  await expect(input).not.toBeVisible()
  await sound.click()
  await expect(input).toHaveValue('保留起音，缩短尾音')
  await expect(page.locator('.sfx-composer')).toContainText('notes.txt')
})

test('时间游标可逐帧定位，播放后可以暂停', async ({ page }) => {
  await withEffect(page)
  const scrubber = page.getByRole('slider', { name: '时间游标' })
  const output = page.getByLabel('当前时间码')
  await page.getByRole('button', { name: '跳到开头' }).click()
  await expect(scrubber).toHaveValue('0')
  await page.getByRole('button', { name: '下一帧' }).click()
  await expect(output).toContainText('00:01')
  await scrubber.focus()
  await scrubber.press('End')
  await expect(scrubber).toHaveValue('179')
  await page.getByRole('button', { name: '上一帧' }).click()
  await expect(output).toContainText('05:28')
  await page.getByRole('button', { name: '跳到开头' }).click()
  await page.getByRole('button', { name: '播放场景', exact: true }).click()
  await expect.poll(async () => Number(await scrubber.inputValue())).toBeGreaterThan(1)
  await page.getByRole('button', { name: '暂停场景', exact: true }).click()
  await expect(page.getByRole('button', { name: '播放场景', exact: true })).toBeVisible()
})

test('特效可吸附移动锚点，逐帧跟随并通过保存的场景恢复绑定', async ({ page }) => {
  await withEffect(page)
  const stage = page.getByTestId('scene-canvas')
  const anchorToggle = page.getByRole('button', { name: '显示移动锚点' })
  await anchorToggle.click()
  await expect(anchorToggle).toHaveAttribute('aria-pressed', 'true')
  await expect(stage).toHaveAttribute('data-anchor-screen-x', /^\d+$/)
  const screenPoint = () => stage.evaluate(node => ({
    x: Number(node.getAttribute('data-anchor-screen-x')),
    y: Number(node.getAttribute('data-anchor-screen-y')),
  }))
  const start = await screenPoint()
  const canvas = stage.locator('canvas')
  await page.getByRole('button', { name: '添加测试护盾到场景' }).dragTo(canvas, { targetPosition: start })
  await expect(track(page, '测试护盾 2')).toBeVisible()
  await expect.poll(async () => (await readItems(page)).find(item => item.name === '测试护盾 2')?.anchor).toBe('preview')
  const original = await readItems(page)
  const trail = original.find(item => item.anchor === 'preview')!
  await page.getByRole('button', { name: '跳到结尾' }).click()
  await expect.poll(async () => {
    const end = await screenPoint()
    return Math.hypot(end.x - start.x, end.y - start.y)
  }).toBeGreaterThan(10)
  await track(page).click()
  // A design opened from a file is shown alone while it is selected; show everything to pick the other instance.
  await page.getByText('显示全部', { exact: true }).click()
  await canvas.click({ position: await screenPoint() })
  await expect.poll(() => page.evaluate(() => JSON.parse(localStorage.getItem('asset-studio.v1.vfx-lab-draft')!).selectedId)).toBe(trail.id)

  await page.getByRole('button', { name: '保存场景', exact: true }).click()
  const dialog = page.getByRole('dialog')
  await dialog.getByLabel('场景名称').fill(saved)
  await dialog.getByRole('button', { name: '保存', exact: true }).click()
  await page.getByRole('button', { name: '打开场景', exact: true }).click()
  await dialog.getByRole('button', { name: '新建空场景' }).click()
  await expect.poll(() => readItems(page)).toHaveLength(0)
  await page.getByRole('button', { name: '打开场景', exact: true }).click()
  await dialog.getByRole('button', { name: new RegExp('^' + saved) }).click()
  await expect.poll(() => readItems(page)).toEqual(original)
  await page.reload()
  await openWorkshop(page)
  await expect(track(page, '测试护盾 2')).toBeVisible()
  await expect.poll(() => readItems(page)).toEqual(original)
})

test('保存场景、另建空场景、刷新和重新载入都能保留独立实例', async ({ page }) => {
  await withEffect(page)
  const expectedItems = await readItems(page)
  await page.getByRole('button', { name: '保存场景', exact: true }).click()
  const dialog = page.getByRole('dialog')
  await dialog.getByLabel('场景名称').fill(saved)
  await dialog.getByRole('button', { name: '保存', exact: true }).click()
  await expect(dialog).toHaveCount(0)
  await page.getByRole('button', { name: '打开场景', exact: true }).click()
  await dialog.getByRole('button', { name: '新建空场景' }).click()
  await expect(track(page)).toHaveCount(0)
  await page.reload()
  await openWorkshop(page)
  await expect(page.getByText('添加场景实例后，可在此安排播放时间。')).toBeVisible()
  await page.getByRole('button', { name: '打开场景', exact: true }).click()
  await dialog.getByRole('button', { name: new RegExp('^' + saved) }).click()
  await expect(track(page)).toBeVisible()
  await expect.poll(() => readItems(page)).toEqual(expectedItems)
  await page.reload()
  await openWorkshop(page)
  await expect(track(page)).toBeVisible()
  await expect.poll(() => readItems(page)).toEqual(expectedItems)
})

test('保存失败时保留表单并说明原因，重试成功后可载入', async ({ page }) => {
  await withEffect(page)
  let full = true
  await page.route('**/__studio/api/scenes', route => {
    if (!full || route.request().method() !== 'POST') return route.fallback()
    full = false
    return route.fulfill({ status: 507, json: { detail: '磁盘空间不足' } })
  })
  await page.getByRole('button', { name: '保存场景', exact: true }).click()
  const dialog = page.getByRole('dialog')
  await dialog.getByLabel('场景名称').fill(saved)
  await dialog.getByRole('button', { name: '保存', exact: true }).click()
  await expect(dialog).toBeVisible()
  await expect(dialog.getByRole('alert')).toContainText('磁盘空间不足')
  await expect(dialog.getByLabel('场景名称')).toHaveValue(saved)
  await dialog.getByRole('button', { name: '保存', exact: true }).click()
  await expect(dialog).toHaveCount(0)
  await page.getByRole('button', { name: '打开场景', exact: true }).click()
  await dialog.getByRole('button', { name: '新建空场景' }).click()
  await expect(track(page)).toHaveCount(0)
  await page.getByRole('button', { name: '打开场景', exact: true }).click()
  await dialog.getByRole('button', { name: new RegExp('^' + saved) }).click()
  await expect(track(page)).toBeVisible()
})

test('逐字输入负坐标与小数缩放按一次操作提交，按钮焦点支持场景快捷键', async ({ page }) => {
  await withEffect(page)
  const x = page.getByLabel(/位置\s*X$/)
  const scale = page.getByLabel('缩放', { exact: true })
  const undo = page.getByRole('button', { name: '撤销', exact: true })
  const asset = page.getByRole('button', { name: '添加测试护盾到场景' })
  const color = page.getByRole('button', { name: '预设颜色：熔岩橙' })
  const cursor = page.getByRole('slider', { name: '时间游标' })
  // Opening the file is itself an undoable step; what follows is measured from here.
  const originalX = Number(await x.inputValue())
  const originalScale = Number(await scale.inputValue())
  const originalColor = await page.getByLabel('颜色', { exact: true }).inputValue()
  const startFrame = await cursor.inputValue()
  await x.fill('')
  await x.pressSequentially('-2.5')
  await x.press('Enter')
  await expect.poll(async () => (await readItems(page))[0].x).toBe(-2.5)
  await asset.focus()
  await page.keyboard.press('Control+z')
  await expect.poll(async () => (await readItems(page))[0].x).toBe(originalX)
  await page.keyboard.press('ArrowRight')
  await expect(cursor).toHaveValue(String(Number(startFrame) + 1))

  await scale.fill('')
  await scale.pressSequentially('0.5')
  await scale.press('Enter')
  await expect.poll(async () => (await readItems(page))[0].scale).toBe(0.5)
  await color.click()
  await expect(color).toBeFocused()
  await page.keyboard.press('Control+z')
  await expect.poll(async () => (await readItems(page))[0].color).toBe(originalColor)
  await page.keyboard.press('Control+z')
  await expect.poll(async () => (await readItems(page))[0].scale).toBe(originalScale)
  await expect(undo).toBeEnabled()
  await page.keyboard.press('ArrowLeft')
  await expect(cursor).toHaveValue(startFrame)
})

test('播放首个 RAF 时间戳早于开始时间时不显示负帧', async ({ page }) => {
  await page.addInitScript(() => {
    const native = window.requestAnimationFrame.bind(window)
    const seen = new WeakSet<FrameRequestCallback>()
    let firstTimestamp: number | undefined
    document.addEventListener('click', event => {
      if (event.target instanceof Element && event.target.closest('button[aria-label="播放场景"]')) {
        firstTimestamp = performance.now() - 1
      }
    }, true)
    window.requestAnimationFrame = cb => native(timestamp => {
      if (firstTimestamp !== undefined && !seen.has(cb)) {
        seen.add(cb)
        cb(firstTimestamp)
      } else cb(timestamp)
    })
  })
  await openWorkshop(page)
  await page.getByRole('button', { name: '跳到开头' }).click()
  const output = page.getByLabel('当前时间码')
  await expect(output).toContainText('00:00')
  const samples = await output.evaluateHandle(node => {
    const seen: string[] = [node.textContent || '']
    const observer = new MutationObserver(() => seen.push(node.textContent || ''))
    observer.observe(node, { characterData: true, subtree: true, childList: true })
    return seen
  })
  await page.getByRole('button', { name: '播放场景', exact: true }).click()
  await expect.poll(async () => Number(await page.getByRole('slider', { name: '时间游标' }).inputValue())).toBeGreaterThan(2)
  await page.getByRole('button', { name: '暂停场景', exact: true }).click()
  const times = await samples.jsonValue()
  expect(times.length).toBeGreaterThan(1)
  expect(times.filter(time => time.includes('-'))).toEqual([])
})

test('解绑并落地保留该帧世界坐标，撤回后恢复锚点和本地偏移', async ({ page }) => {
  await withEffect(page)
  const stage = page.getByTestId('scene-canvas')
  await page.getByRole('button', { name: '显示移动锚点' }).click()
  await expect(stage).toHaveAttribute('data-anchor-screen-x', /^\d+$/)
  const point = await stage.evaluate(node => ({
    x: Number(node.getAttribute('data-anchor-screen-x')),
    y: Number(node.getAttribute('data-anchor-screen-y')),
  }))
  await page.getByRole('button', { name: '添加测试护盾到场景' }).dragTo(stage.locator('canvas'), { targetPosition: point })
  const detach = page.getByRole('button', { name: '解绑并落地' })
  await expect(detach).toBeVisible()
  const frame = Number(await page.getByRole('slider', { name: '时间游标' }).inputValue())
  const phase = frame / 120 * Math.PI * 2
  const before = await readItems(page)
  const bound = before.find(item => item.anchor === 'preview')!
  expect(bound.name).toBe('测试护盾 2')
  await detach.click()
  await expect(detach).toHaveCount(0)
  const after = (await readItems(page)).find(item => item.id === bound.id)!
  expect(after.anchor).toBeUndefined()
  expect(after.x).toBeCloseTo(bound.x + Math.sin(phase) * 2.15, 1)
  expect(after.z).toBeCloseTo(bound.z + Math.cos(phase) * 0.92 - 1.35, 1)
  await page.getByRole('button', { name: '撤销', exact: true }).click()
  await expect(detach).toBeVisible()
  await expect.poll(() => readItems(page)).toEqual(before)
})

test.describe('390px 窄屏', () => {
  test.use({ viewport: { width: 390, height: 844 } })

  test('检查器的关闭与可见按钮不重叠，时间轴标签保持单行', async ({ page }) => {
    await withEffect(page)
    const label = page.locator('.ruler-row .track-label')
    await expect(label).toContainText('实例轨道')
    const lineCount = await label.evaluate(element => {
      const text = [...element.childNodes].find(node => node.nodeType === Node.TEXT_NODE && node.textContent?.includes('实例轨道'))
      if (!text) throw new Error('时间轴标签缺少可测量的文字节点')
      const range = document.createRange()
      const start = text.textContent!.indexOf('实例轨道')
      range.setStart(text, start)
      range.setEnd(text, start + '实例轨道'.length)
      return new Set([...range.getClientRects()].map(rect => Math.round(rect.top))).size
    })
    expect(lineCount).toBe(1)
    await page.getByRole('button', { name: '打开检查器' }).click()
    const panel = page.getByRole('complementary', { name: '实例属性面板' })
    const close = panel.getByRole('button', { name: '关闭检查器' })
    const visibility = panel.getByRole('button', { name: '可见', exact: true })
    await expect(close).toBeVisible()
    await expect(visibility).toBeVisible()
    const [a, b] = await Promise.all([close.boundingBox(), visibility.boundingBox()])
    if (!a || !b) throw new Error('检查器按钮缺少可交互边界')
    const overlapWidth = Math.max(0, Math.min(a.x + a.width, b.x + b.width) - Math.max(a.x, b.x))
    const overlapHeight = Math.max(0, Math.min(a.y + a.height, b.y + b.height) - Math.max(a.y, b.y))
    expect(overlapWidth * overlapHeight).toBe(0)
    await visibility.click()
    const hidden = panel.getByRole('button', { name: '已隐藏', exact: true })
    await expect(hidden).toHaveAttribute('aria-pressed', 'false')
    await hidden.click()
    await expect(visibility).toHaveAttribute('aria-pressed', 'true')
    await close.click()
    await expect(panel).toBeHidden()
  })

  test('可展开资源库，用搜索和筛选添加资产，再打开检查器', async ({ page }) => {
    await openWorkshop(page)
    await openDesign(page, 'shield', '测试护盾')
    await openDesign(page, 'weather', '测试雨天')
    const library = page.getByRole('complementary', { name: '资源面板', includeHidden: true })
    await expect(library).toBeHidden()
    await page.getByRole('button', { name: '打开资产库' }).click()
    await expect(library).toBeVisible()
    await page.getByRole('button', { name: '战斗', exact: true }).click()
    await expect(page.getByRole('button', { name: '添加测试雨天到场景' })).toHaveCount(0)
    await page.getByRole('button', { name: '#测试', exact: true }).click()
    await page.getByRole('textbox', { name: '搜索资产' }).fill('护盾')
    await expect(page.getByRole('button', { name: '添加测试雨天到场景' })).toHaveCount(0)
    await page.getByRole('button', { name: '添加测试护盾到场景' }).click()
    await expect(library).toBeHidden()
    await expect(track(page, '测试护盾 2')).toBeVisible()
    await page.getByRole('button', { name: '打开检查器' }).click()
    const inspector = page.getByRole('complementary', { name: '实例属性面板' })
    await expect(inspector).toBeVisible()
    await inspector.getByRole('button', { name: '关闭检查器' }).click()
    await expect(inspector).toBeHidden()
    expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(390)
  })
})
