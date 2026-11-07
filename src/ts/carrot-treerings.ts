import type {
    initialize as Iinitialize,
    CARROT_Model,
    CARROT_Output,
    CARROT_Meta,
} from "./carrot-model.d.ts"



class CARROT_TreeringsModel implements CARROT_Model {
    async process_image(
        image: File, 
        px_per_mm: number, 
        progress_callback?: (status: { i: number; n: number; }) => Promise<void> | void
    ): Promise<CARROT_Output | Error> {
        console.log('CARROT-TREERINGS')
        return new Error('TODO')
    }

    static readonly meta: CARROT_Meta = {
        modeltype: 'carrot-treerings'
    }
}




export const initialize:typeof Iinitialize = async (path?:string) => {
    const onnxsource:string|Uint8Array =
        path ?? (await import('./onnxbytes.ts')).onnxbytes
    
    return new CARROT_TreeringsModel();
}


