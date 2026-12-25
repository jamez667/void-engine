//! A bare shelf packer for the glyph/icon atlas. Allocations are never
//! freed individually — glyphs and icons live for the process's lifetime,
//! so there is no fragmentation to manage, only "does the next row fit."

/// Packs fixed-size rects into rows ("shelves") left to right, starting a
/// new shelf when a rect doesn't fit the current row's width, and growing
/// the shelf's height to the tallest rect placed in it so far.
pub struct ShelfPacker {
    width: u32,
    height: u32,
    cursor_x: u32,
    cursor_y: u32,
    shelf_h: u32,
}

impl ShelfPacker {
    pub fn new(width: u32, height: u32) -> Self {
        ShelfPacker { width, height, cursor_x: 0, cursor_y: 0, shelf_h: 0 }
    }

    pub fn width(&self) -> u32 { self.width }
    pub fn height(&self) -> u32 { self.height }

    /// Place a `w`×`h` rect, returning its top-left corner, or `None` if
    /// the atlas is full (the caller has no recourse here but to have
    /// sized the atlas generously — resizing a live texture mid-frame
    /// would mean re-uploading every previously packed glyph/icon, which
    /// this renderer's "redraw only on demand" budget has no room for).
    pub fn alloc(&mut self, w: u32, h: u32) -> Option<(u32, u32)> {
        if w > self.width || h > self.height { return None; }
        if self.cursor_x + w > self.width {
            self.cursor_x = 0;
            self.cursor_y += self.shelf_h;
            self.shelf_h = 0;
        }
        if self.cursor_y + h > self.height { return None; }
        let pos = (self.cursor_x, self.cursor_y);
        self.cursor_x += w;
        self.shelf_h = self.shelf_h.max(h);
        Some(pos)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packs_left_to_right_then_wraps_shelves() {
        let mut p = ShelfPacker::new(100, 100);
        assert_eq!(p.alloc(40, 10), Some((0, 0)));
        assert_eq!(p.alloc(40, 10), Some((40, 0)));
        // Doesn't fit the remaining 20px of this row's width -> new shelf.
        assert_eq!(p.alloc(30, 10), Some((0, 10)));
    }

    #[test]
    fn shelf_height_is_the_tallest_item_placed_in_it() {
        let mut p = ShelfPacker::new(100, 100);
        p.alloc(10, 30);
        p.alloc(10, 5);
        // Next shelf starts below the tallest item in the first (30), not the shortest.
        assert_eq!(p.alloc(100, 1), Some((0, 30)));
    }

    #[test]
    fn returns_none_once_the_atlas_is_full() {
        let mut p = ShelfPacker::new(10, 10);
        assert_eq!(p.alloc(10, 10), Some((0, 0)));
        assert_eq!(p.alloc(1, 1), None);
    }

    #[test]
    fn an_oversized_rect_never_fits() {
        let mut p = ShelfPacker::new(10, 10);
        assert_eq!(p.alloc(11, 1), None);
    }
}
